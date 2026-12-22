import numpy as np
import pandas as pd
import pytest
import torch

from echoef.data import EchoDataset, TracingDataset, clip_indices, clip_starts, load_table, read_video
from echoef.evaluate import conformal_factor
from echoef.models import FrameEF, UNet, VideoEF, beta_nll, build
from echoef.synthetic import make_dataset


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    make_dataset(path, n=40)
    return path


def test_splits_do_not_overlap(root):
    parts = [set(load_table(root, s).FileName) for s in ("TRAIN", "VAL_SELECT", "VAL_CALIB", "TEST")]
    assert sum(map(len, parts)) == len(set.union(*parts)) == 40
    assert parts[1] | parts[2] == set(load_table(root, "VAL").FileName)


def test_clips_stay_inside_video():
    for n in (1, 10, 63, 64, 200):
        for s in clip_starts(n, 32, 2, 5):
            idx = clip_indices(n, 32, 2, s)
            assert len(idx) == 32 and idx.min() >= 0 and idx.max() < n


def test_dataset_shapes(root):
    x, y = EchoDataset(root, "TRAIN", 30, 40, augment=True)[0]
    assert x.shape == (3, 32, 112, 112) and 0 < y < 100


def test_tracing_mask_matches_chamber(root):
    """The outlined area must be dark, and smaller when the heart has emptied."""
    data = TracingDataset(root, "TRAIN", 0, 1)
    full, empty = data[0], data[1]
    assert full[1].sum() > empty[1].sum() > 100
    image, mask = full
    assert image[mask > 0].mean() < image[(mask == 0) & (image > 0)].mean()


@pytest.mark.parametrize("cls", [VideoEF, FrameEF])
def test_full_models_run_and_learn(cls):
    model = cls(pretrained=False)
    mean, logvar = model(torch.randn(2, 3, 8, 112, 112))
    assert mean.shape == logvar.shape == (2,)
    beta_nll(mean, logvar, torch.tensor([30.0, 60.0])).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_frame_model_ignores_order_and_video_model_does_not():
    torch.manual_seed(0)
    x = torch.randn(1, 3, 16, 112, 112)
    shuffled = x[:, :, torch.randperm(16, generator=torch.Generator().manual_seed(1))]
    frame, video = build("tiny-frame").eval(), build("tiny-video").eval()
    with torch.no_grad():
        assert torch.allclose(frame(x)[0], frame(shuffled)[0], atol=1e-3)
        # Compare features: an untrained head shrinks real differences to almost nothing.
        a, b = video.net(x), video.net(shuffled)
        assert (a - b).norm() > 1e-3 * a.norm()


def test_unet_shape():
    assert UNet()(torch.randn(2, 1, 112, 112)).shape == (2, 1, 112, 112)


def test_conformal_coverage():
    rng = np.random.default_rng(0)

    def sample(n):
        sigma = rng.uniform(2, 8, n)
        return pd.DataFrame(dict(ef=50 + rng.normal(0, 3 * sigma), pred=50.0, sigma=sigma))

    q, test = conformal_factor(sample(2000)), sample(20000)
    assert abs((abs(test.ef - test.pred) <= q * test.sigma).mean() - 0.9) < 0.03


def test_unreadable_video(tmp_path):
    (tmp_path / "x.avi").write_text("nope")
    with pytest.raises(ValueError):
        read_video(tmp_path / "x.avi")
