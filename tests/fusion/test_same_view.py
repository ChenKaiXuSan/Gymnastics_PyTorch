"""Regression tests for the source of both the input and recovery target."""
import pytest
import torch
from omegaconf import OmegaConf

from fusion.data import build_datamodule
from fusion.data.windows import duplicate_source
from fusion.train import compose_config, build_module


@pytest.mark.parametrize("source", ["a", "b"])
def test_single_source_replays_damage_and_target(source):
    cfg = compose_config(["data=synthetic", "data.num_workers=0", "data.cycle_target.enabled=false",
                          "corruption.view_probability=1", "data.single_source=" + source])
    dm = build_datamodule(OmegaConf.to_container(cfg.data, resolve=True))
    dm.setup("fit")
    batch = next(iter(dm.val_dataloader()))
    assert batch["corruption_mask_a"].any()
    assert not batch["cycle_confidence"].any()
    assert not dm.dataset("train")[0]["reference_valid"].any()
    cfg.data.single_source = None
    dual = build_datamodule(OmegaConf.to_container(cfg.data, resolve=True))
    dual.setup("fit")
    raw = next(iter(dual.val_dataloader()))
    assert not torch.equal(raw["pose_a"], raw["pose_b"])
    for field in ("pose", "valid", "depth", "clean", "clean_valid", "corruption_mask"):
        for view in ("a", "b"):
            assert torch.equal(batch[f"{field}_{view}"], raw[f"{field}_{source}"])
    assert torch.equal(batch["phase"], raw["phase"])
    assert torch.equal(batch["reference"], raw["reference"])
    net = build_module(cfg)
    y = net(batch)
    assert torch.allclose(y.base_pose, batch["pose_a"], atol=1e-6)
    assert torch.equal(y.cross_feature_a, y.cross_feature_b)
    target, valid = net._clean_target(batch)
    assert torch.equal(valid, batch["clean_valid_a"])
    assert torch.allclose(target, batch["clean_a"], atol=1e-6)
    loss = net._losses(y, batch).total
    assert torch.isfinite(loss)
    loss.backward()
    assert net.model.residual.mlp[-1].weight.grad.abs().sum() > 0


def test_single_source_guards():
    with pytest.raises(ValueError):
        duplicate_source({}, "c")
    for override in ("data.train_with_reference=true", "data.cycle_target.enabled=true"):
        cfg = compose_config(["data=synthetic", "data.single_source=a",
                              "data.cycle_target.enabled=false", override])
        with pytest.raises(ValueError, match="single_source"):
            build_datamodule(OmegaConf.to_container(cfg.data, resolve=True))


def test_common_support_and_different_coverage():
    from fusion.analysis.same_view import matched_mask
    va = torch.tensor([[[1,1,1,1,1], [1,1,1,1,0], [1,1,1,1,1]]], dtype=torch.bool)
    vb = torch.tensor([[[1,1,1,0,1], [1,1,0,0,1], [1,1,1,1,1]]], dtype=torch.bool)
    b = dict(valid_a=va, valid_b=vb, reference_valid=torch.ones_like(va),
             frame_mask=torch.tensor([[True, True, False]]))
    subset = torch.tensor([1,1,1,1,0], dtype=torch.bool)
    assert matched_mask(b, subset).tolist() == [[[True, True, True, False, False], [False]*5, [False]*5]]


def test_replay_and_pairing(tmp_path):
    from fusion.analysis.same_view import DATASETS, LEVELS, METHODS, evaluate_level
    from fusion.analysis.same_view_report import combine, compare
    from fusion.analysis.same_view_tables import render
    from fusion.external.published.stats import holm
    cfg = compose_config(["experiment=smoke", "data.num_workers=0", "data.cycle_target.enabled=false"])
    dm = build_datamodule(OmegaConf.to_container(cfg.data, resolve=True))
    dm.setup("test")
    net = build_module(cfg).eval()
    frozen = evaluate_level(dm, {"AB": net}, "cpu", "2")
    trained = evaluate_level(dm, {"Train-A": net, "Train-B": net}, "cpu", "2")
    def job(record):
        return {"levels": {"2": record}, "test_subjects": list(dm.split.test)}
    both = combine(job(frozen), job(trained), "2")
    assert both["matched"]["AA"] == both["matched"]["Train-A"]
    assert both["matched"]["BB"] == both["matched"]["Train-B"]
    trained["input_sha256"] = "different"
    with pytest.raises(ValueError, match="inputs"):
        combine(job(frozen), job(trained), "2")
    scores = {key: {str(i): i+j for i in range(8)} for j,key in enumerate(METHODS)}
    rows, tests = [], []
    for ds in DATASETS:
        items = []
        for level in LEVELS:
            for support in ("available","matched"):
                rows += [dict(dataset=ds, level=level, support=support, method=key,
                              mean_mm=20., sd_mm=2., coverage=.75) for key in METHODS]
            items += compare(scores, ds, level)
        assert len(items) == 40
        assert items[0]["first"] == "AA" and items[0]["second"] == "AB"
        assert items[0]["difference_mm"] == -5 and items[0]["second_better"] == 0
        for item, p in zip(items, holm([x["p_raw"] for x in items])):
            item["p_holm"] = p
        tests += items
    for lang in ("en", "zh"):
        render(rows, tests, tmp_path / lang, lang)
        assert len((tmp_path / lang / "same_view_main.tex").read_text().splitlines()) == 4
        assert (tmp_path / lang / "same_view_fit3d.tex").read_text().count("0/8") == 40
