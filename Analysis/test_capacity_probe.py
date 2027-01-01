"""Capacity probe: fitting, scoring and stage guards (synthetic data only)."""
import numpy as np
import pandas as pd
import pytest

from Analysis import capacity_probe_analysis as an
from Training import capacity_probe as cp

FIT = dict(fit_lr=0.01, fit_steps=600, fit_batch=512)


def synthetic(policy_from=0, value_from=4, shuffled_from=512):
    rows = []
    for c in an.PC["cells"]:
        for s in range(an.N_SEEDS):
            for w in an.PC["widths"]:
                for t, start in (("policy", policy_from), ("value", value_from), ("shuffled", shuffled_from)):
                    ok = w >= start
                    rows.append(dict(stage="claim", cell=c, seed=s, teacher_success=1.0, target=t, width=w,
                                     score=0.99 if ok else 0.5, success=(1.0 if ok else 0.3) if t == "policy" else np.nan))
    return pd.DataFrame(rows)


def test_expected_pattern():
    w = an.widths(synthetic())
    assert all(an.check(w).values())
    assert set(w.policy) == {0.0} and set(w.value) == {4.0} and np.isinf(w.shuffled).all()


def test_hard_policy_is_called_hard_and_uncalibrated_probe_gives_no_verdict():
    hard = an.widths(synthetic(policy_from=512))
    assert an.verdict(hard[hard.cell == "ppo_exp1"]) == "policy hard: S present"
    bad = an.widths(synthetic(shuffled_from=2))
    assert an.verdict(bad[bad.cell == "ppo_exp1"]) == "probe not calibrated"


def test_one_lucky_width_does_not_count():
    df = synthetic(policy_from=32)
    df.loc[(df.target == "policy") & (df.width == 1), ["success"]] = 1.0
    assert set(an.widths(df).policy) == {32.0}


def test_copies_separate_linear_from_nonlinear_targets():
    import torch
    torch.manual_seed(0)
    x = np.random.default_rng(0).uniform(-1, 1, (2000, 2)).astype(np.float32)
    linear, xor = (x[:, 0] > 0).astype(int), ((x[:, 0] > 0) ^ (x[:, 1] > 0)).astype(int)
    assert cp.agreement(cp.fit(cp.make_net(2, 0, 2), x, linear, FIT, True, 0), x, linear) > 0.95
    assert cp.agreement(cp.fit(cp.make_net(2, 0, 2), x, xor, FIT, True, 0), x, xor) < 0.7
    assert cp.agreement(cp.fit(cp.make_net(2, 32, 2), x, xor, FIT, True, 0), x, xor) > 0.95


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_fit_accepts_either_integer_width(dtype):
    x = np.random.default_rng(0).uniform(-1, 1, (64, 2)).astype(np.float32)
    cp.fit(cp.make_net(2, 0, 2), x, (x[:, 0] > 0).astype(dtype), dict(FIT, fit_steps=2), True, 0)


def test_shuffled_labels_are_a_function_of_the_observation():
    x = np.array([[0, 1], [1, 0], [0, 1], [2, 2]], np.float32)
    y = cp.shuffled_labels(x, 5, 0)
    assert y[0] == y[2] and y.shape == (4,)


def test_stage_guards():
    with pytest.raises(SystemExit):
        cp.check_stage("gate", 3)
    cp.check_stage("gate", 100)
    assert cp.prereg_is_frozen() in (True, False)


def test_script_runs_end_to_end(tmp_path, monkeypatch, capsys):
    csv, fig = tmp_path / "x.csv", tmp_path / "x.png"
    synthetic().to_csv(csv, index=False)
    monkeypatch.setattr("sys.argv", ["prog", "--csv", str(csv), "--fig", str(fig)])
    an.main()
    out = capsys.readouterr().out
    assert out.count("HELD") == 3 and fig.stat().st_size > 0
    synthetic().iloc[30:].to_csv(csv, index=False)
    with pytest.raises(ValueError, match="1 teachers missing"):
        an.load(csv)
