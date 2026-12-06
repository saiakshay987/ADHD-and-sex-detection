"""project_score on tiny hand-computed examples, including the 2x female-ADHD weight."""
import numpy as np
import pytest

from src.metrics import per_group_report, project_score, sample_weights, score_components

# children: female-ADHD, male-ADHD, female-control, male-control
Y_ADHD = [1, 1, 0, 0]
Y_SEX = [1, 0, 1, 0]


def test_sample_weights():
    assert sample_weights(Y_ADHD, Y_SEX).tolist() == [2, 1, 1, 1]


def test_perfect_predictions_score_one():
    assert project_score(Y_ADHD, Y_SEX, Y_ADHD, Y_SEX) == pytest.approx(1.0)


def test_weighted_f1_by_hand():
    # ADHD: pred [0,1,1,0] -> TP = 1 (w1), FN = 2 (female-ADHD, w2), FP = 1 (w1)
    #       weighted F1 = 2*1 / (2*1 + 2 + 1) = 0.4   (unweighted would be 0.5)
    # Sex:  pred [1,1,1,0] -> TP = 2 + 1 = 3, FP = 1, FN = 0 -> F1 = 6 / 7
    comp = score_components(Y_ADHD, Y_SEX, [0, 1, 1, 0], [1, 1, 1, 0])
    assert comp["f1_adhd"] == pytest.approx(0.4)
    assert comp["f1_sex"] == pytest.approx(6 / 7)
    assert comp["score"] == pytest.approx((0.4 + 6 / 7) / 2)


def test_missing_female_adhd_costs_double():
    # Missing the female-ADHD child (weight 2) vs missing the male-ADHD child (weight 1).
    miss_female = project_score(Y_ADHD, Y_SEX, [0, 1, 0, 0], Y_SEX)
    miss_male = project_score(Y_ADHD, Y_SEX, [1, 0, 0, 0], Y_SEX)
    # female missed: TP 1, FN 2 -> 2/(2+2)=0.5 ; male missed: TP 2, FN 1 -> 4/5 = 0.8
    assert miss_female == pytest.approx((0.5 + 1) / 2)
    assert miss_male == pytest.approx((0.8 + 1) / 2)


def test_probabilities_and_thresholds():
    p = np.array([0.6, 0.4, 0.2, 0.1])
    assert project_score(Y_ADHD, Y_SEX, p, Y_SEX) == pytest.approx((0.8 + 1) / 2)
    assert project_score(Y_ADHD, Y_SEX, p, Y_SEX, t_adhd=0.3) == pytest.approx(1.0)


def test_per_group_report():
    rep = per_group_report(Y_ADHD, Y_SEX, [1, 0, 1, 0])
    assert rep.loc["female-ADHD", "recall"] == 1.0
    assert rep.loc["male-ADHD", "recall"] == 0.0
    assert rep.loc["female-control", "pred_pos_rate"] == 1.0
    assert np.isnan(rep.loc["male-control", "recall"])
    assert rep["n"].sum() == 4


def test_project_score_matches_brief_reference():
    """src.metrics.project_score equals the brief's reference implementation on random inputs."""
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = int(rng.integers(30, 300))
        y_adhd, y_sex = rng.integers(0, 2, n), rng.integers(0, 2, n)
        p_adhd, p_sex = rng.integers(0, 2, n), rng.integers(0, 2, n)
        w = 1 + ((y_adhd == 1) & (y_sex == 1))
        ref = (f1_score(y_adhd, p_adhd, sample_weight=w)
               + f1_score(y_sex, p_sex, sample_weight=w)) / 2
        assert project_score(y_adhd, y_sex, p_adhd, p_sex) == pytest.approx(ref)
