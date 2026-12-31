"""Scoring logic, on synthetic tables (no experimental results are used here)."""
import pandas as pd
import pytest

from Analysis import rl_positive_control_analysis as an
from Training import memory_control as mc


def table(lstm=lambda d: 1.0):
    rows = []
    for a in an.AGENTS:
        for d in an.RUNGS:
            for s in range(an.N_SEEDS):
                v = lstm(d) if a == "mc_lstm" else (1.0 if d < an.WINDOW[a] else 0.5)
                rows.append(dict(stage="claim", agent=a, gap=d, seed=s, success_rate=v))
    return pd.DataFrame(rows)


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(an, "REPS", 50)


def test_expected_pattern_passes():
    df = table()
    assert all(an.check_predictions(an.aggregate(df)).values()) and an.leaks(df).empty


def test_falling_lstm_fails_attribution_only():
    held = list(an.check_predictions(an.aggregate(table(lambda d: 1 - d / 20))).values())
    assert held == [True, True, False]


def test_leak_is_detected():
    df = table()
    df.loc[(df.agent == "mc_ff_k4") & (df.gap == 6) & (df.seed == 3), "success_rate"] = 1.0
    assert len(an.leaks(df)) == 1


def test_load_rejects_gate_rows_and_missing_runs(tmp_path):
    p = tmp_path / "x.csv"
    table().iloc[1:].to_csv(p, index=False)
    with pytest.raises(ValueError, match="1 runs missing"):
        an.load(p)
    table().assign(stage="gate").to_csv(p, index=False)
    with pytest.raises(ValueError, match="never evidence"):
        an.load(p)


def test_queue_sizes_and_stage_guards(tmp_path):
    assert len(mc.build_queue("claim", "passive")) == 180
    assert len(mc.build_queue("claim", "active")) == 40
    assert len(mc.build_queue("gate", "passive")) == 18
    with pytest.raises(SystemExit):
        mc.check_stage("gate", 0)
    draft, frozen = tmp_path / "d.md", tmp_path / "f.md"
    draft.write_text("**Status:** DRAFT. Change to `**Status:** FROZEN` later")
    frozen.write_text("**Status:** FROZEN")
    assert not mc.prereg_is_frozen(draft) and mc.prereg_is_frozen(frozen)


def test_shared_hyperparameters_are_identical():
    own = {"config_id", "algo", "stack_k", "net_arch", "lstm_hidden", "lstm_forget_bias"}
    cfgs = [mc.load_config(f"configs/{a}.yaml") for a in mc.AGENTS]
    shared = [{k: v for k, v in c.items() if k not in own} for c in cfgs]
    assert shared[0] == shared[1] == shared[2]


def test_forget_bias_sets_only_the_forget_gate():
    import torch
    from types import SimpleNamespace
    a, c = torch.nn.LSTM(3, 4), torch.nn.LSTM(3, 4)
    before = a.bias_ih_l0.detach().clone()
    mc.set_forget_bias(SimpleNamespace(lstm_actor=a, lstm_critic=c), 1.0)
    for m in (a, c):
        assert torch.all(m.bias_ih_l0[4:8] + m.bias_hh_l0[4:8] == 1.0)
    keep = [0, 1, 2, 3] + list(range(8, 16))
    assert torch.equal(a.bias_ih_l0[keep], before[keep])


def test_verdicts_match_ground_truth_on_expected_pattern():
    assert an.verdicts(an.aggregate(table())) == an.expected_verdicts()


def test_incapable_lstm_gives_no_verdict_about_the_task():
    got = an.verdicts(an.aggregate(table(lambda d: 1.0 if d < 8 else 0.5)))
    assert set(got.values()) == {"implementation not capable"}


def test_unlearned_but_solvable_rung_is_disqualified():
    df = table()
    df.loc[(df.agent == "mc_ff_k8") & (df.gap == 6), "success_rate"] = 0.75
    got = an.verdicts(an.aggregate(df))
    assert got["mc_ff_k8", 6] == "disqualified" and got["mc_ff_k4", 6] == "can test A"


def test_real_preregistration_is_readable():
    assert mc.prereg_is_frozen() in (True, False)


def test_script_runs_end_to_end_and_writes_the_figure(tmp_path, monkeypatch, capsys):
    csv, fig = tmp_path / "x.csv", tmp_path / "x.png"
    table().to_csv(csv, index=False)
    monkeypatch.setattr("sys.argv", ["prog", "--csv", str(csv), "--fig", str(fig)])
    an.main()
    out = capsys.readouterr().out
    assert out.count("HELD") == 4 and "MISSED" not in out and fig.stat().st_size > 0
