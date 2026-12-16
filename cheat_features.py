"""
Feature extraction + custom transformers for the Preparation, Training and Presentation notebooks.
Kept in a .py file so preprocessor.pkl / model.pkl can be loaded in other notebooks.

The 4D -> 2D step (William's features from Explore) lives here too, so new match
recordings go through the exact same extraction as the training data.
"""

import numpy as np
import pandas as pd
from sklearn import set_config
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel

set_config(transform_output="pandas")

N_ENGAGEMENTS = 30
N_TICKS = 192
ANCHOR_TICK = 160   # 5 second mark every engagement is lined up on (see Explore)

# final 15 features picked at the end of Explore
FEATURE_COLS = [
    # Group 1: Recoil & Drift
    "initial_shot_pitch", "last_shot_pitch", "burst_pitch_delta", "recoil_rate", "excess_drift",
    # Group 2: Aim Accuracy & Hitbox Lock
    "first_shot_error_2d", "mean_firing_error_2d", "pct_firing_in_hitbox",
    # Group 3: Pre-Aim, Tracking & Dynamics
    "time_on_target_until_fire", "snap_time", "firing_variance", "angular_jerk",
    # Group 4: Firing Timing & Regime Flags
    "total_firing_ticks", "pre_anchor_firing_ticks", "is_one_tap",
]

# aim timelines: the curves from Explore's plots, averaged into 8-tick (0.25s) bins
BIN_TICKS = 8
TIMELINES = {
    "err2d": "2D crosshair distance to victim (Explore plot 2)",
    "pitcherr": "vertical crosshair error, signed (Explore plot 4)",
    "firing": "firing rate (Explore plot 1)",
    "yawspeed": "horizontal mouse movement |DeltaYaw|",
    "pitchspeed": "vertical mouse movement |DeltaPitch|",
}
TIMELINE_COLS = {
    name: [f"{name}_t{t:03d}" for t in range(0, N_TICKS, BIN_TICKS)] for name in TIMELINES
}


# ---------------------------------------------------------------------------
# 4D -> 2D: one row per engagement
# ---------------------------------------------------------------------------

def signed_log1p(X):
    """log1p that keeps the sign, for heavy tails on both sides (e.g. snap_time, excess_drift)."""
    return np.sign(X) * np.log1p(np.abs(X))


def wrap_deg(angle):
    """Wrap angles cleanly into [-180, 180] degrees."""
    return (angle + 180.0) % 360.0 - 180.0


def _engagement_features(clips):
    """clips: (n_clips, 192, 5) -> DataFrame with one row per clip (same math as Explore)."""
    N, n_ticks, _ = clips.shape
    dyaw = wrap_deg(clips[:, :, 0])
    dpitch = clips[:, :, 1]
    vyaw = wrap_deg(clips[:, :, 2])
    vpitch = clips[:, :, 3]
    firing = clips[:, :, 4] > 0.5

    err_2d = np.hypot(vyaw, vpitch)
    ang_speed = np.hypot(dyaw, dpitch)
    ang_jerk = np.abs(np.diff(ang_speed, axis=1, prepend=ang_speed[:, :1]))

    # first/last firing tick (fallback to the anchor tick if they never fired)
    has_fire = firing.any(axis=1)
    first_fire = np.where(has_fire, np.argmax(firing, axis=1), ANCHOR_TICK)
    last_fire = np.where(has_fire, n_ticks - 1 - np.argmax(firing[:, ::-1], axis=1), ANCHOR_TICK)
    idx = np.arange(N)

    total_firing_ticks = firing.sum(axis=1)
    pre_anchor_firing_ticks = firing[:, 128:ANCHOR_TICK].sum(axis=1)

    ticks_grid = np.arange(n_ticks)[None, :]
    pre_fire_mask = (ticks_grid >= 96) & (ticks_grid < first_fire[:, None])
    time_on_target_until_fire = ((err_2d <= 2.5) & pre_fire_mask).sum(axis=1)

    snap_start = np.clip(first_fire - 8, 0, n_ticks - 1)
    snap_time = err_2d[idx, snap_start] - err_2d[idx, first_fire]

    fire_counts = np.maximum(total_firing_ticks, 1)
    # std of the 2D error while firing (0 if fewer than 2 firing ticks)
    fire_err = np.where(firing, err_2d, 0.0)
    mean_err = fire_err.sum(axis=1) / fire_counts
    sq_dev = np.where(firing, (err_2d - mean_err[:, None]) ** 2, 0.0)
    firing_variance = np.sqrt(sq_dev.sum(axis=1) / fire_counts)

    angular_jerk = np.percentile(ang_jerk[:, 128:n_ticks], 95, axis=1)

    first_yaw = vyaw[idx, first_fire]
    last_yaw = vyaw[idx, last_fire]
    initial_shot_pitch = vpitch[idx, first_fire]
    last_shot_pitch = vpitch[idx, last_fire]
    burst_pitch_delta = last_shot_pitch - initial_shot_pitch
    first_to_last_shot_drift = np.hypot(wrap_deg(last_yaw - first_yaw), burst_pitch_delta)

    pct_firing_in_hitbox = ((err_2d <= 2.5) & firing).sum(axis=1) / fire_counts
    first_shot_error_2d = err_2d[idx, first_fire]

    df = pd.DataFrame({
        "initial_shot_pitch": initial_shot_pitch,
        "last_shot_pitch": last_shot_pitch,
        "burst_pitch_delta": burst_pitch_delta,
        # Explore divided by total_firing_ticks directly, which is inf when they never fired
        "recoil_rate": burst_pitch_delta / fire_counts,
        "excess_drift": first_to_last_shot_drift - first_shot_error_2d,
        "first_shot_error_2d": first_shot_error_2d,
        "mean_firing_error_2d": mean_err,
        "pct_firing_in_hitbox": pct_firing_in_hitbox,
        "time_on_target_until_fire": time_on_target_until_fire,
        "snap_time": snap_time,
        "firing_variance": firing_variance,
        "angular_jerk": angular_jerk,
        "total_firing_ticks": total_firing_ticks,
        "pre_anchor_firing_ticks": pre_anchor_firing_ticks,
        "is_one_tap": (total_firing_ticks <= 2).astype(int),
        # past CS:GO's 89 degree pitch clamp = angle manipulation (rule, not a model feature)
        "pitch_out_of_bounds": (np.abs(dpitch) > 89).any(axis=1).astype(int),
    })

    # aim timelines, one column per 8-tick bin
    curves = {
        "err2d": err_2d,
        "pitcherr": vpitch,
        "firing": firing.astype(np.float32),
        "yawspeed": np.abs(dyaw),
        "pitchspeed": np.abs(dpitch),
    }
    timeline = pd.concat(
        [pd.DataFrame(curve.reshape(N, -1, BIN_TICKS).mean(axis=2), columns=TIMELINE_COLS[name])
         for name, curve in curves.items()],
        axis=1,
    )
    return pd.concat([df, timeline], axis=1).astype("float32")


def extract_engagement_table(X_4d, player_ids=None, y_players=None, chunk_players=500):
    """
    (n_players, 30, 192, 5) -> 2D table with one row per engagement.
    Done in chunks of players so we never hold the full 288,000 x 192 intermediates in memory.
    """
    n_players, n_eng = X_4d.shape[:2]
    if player_ids is None:
        player_ids = np.arange(n_players)

    parts = []
    for start in range(0, n_players, chunk_players):
        chunk = np.asarray(X_4d[start:start + chunk_players], dtype=np.float32)
        parts.append(_engagement_features(chunk.reshape(-1, chunk.shape[2], chunk.shape[3])))
    df = pd.concat(parts, ignore_index=True)

    df.insert(0, "engagement", np.tile(np.arange(n_eng), n_players))
    df.insert(0, "player_id", np.repeat(player_ids, n_eng))
    if y_players is not None:
        df["is_cheater"] = np.repeat(np.asarray(y_players), n_eng).astype(int)
    return df


# ---------------------------------------------------------------------------
# Clustering: similarity to "engagement types"
# ---------------------------------------------------------------------------

# how each Explore feature gets scaled (used for KMeans and by the preprocessor)
SKEWED_COLS = ["first_shot_error_2d", "mean_firing_error_2d", "firing_variance", "angular_jerk",
               "time_on_target_until_fire", "total_firing_ticks", "pre_anchor_firing_ticks"]
SIGNED_COLS = ["initial_shot_pitch", "last_shot_pitch", "burst_pitch_delta", "recoil_rate",
               "excess_drift", "snap_time"]
OTHER_COLS = ["pct_firing_in_hitbox", "is_one_tap"]

# names for the 5 KMeans engagement types (KMeans with random_state=42 on the training players)
ENGAGEMENT_TYPES = {3: "one-taps", 0: "quick bursts", 1: "late spray", 4: "normal spray", 2: "long spray, way off"}


def explore_scaler():
    """log1p (skewed) / signed log1p (long tails both ways) + StandardScaler for the 15 Explore features.
    Lives here so Explore and Preparation cluster on exactly the same scaled features."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    return ColumnTransformer([
        ("skewed", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                             ("scale", StandardScaler())]), SKEWED_COLS),
        ("signed", Pipeline([("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
                             ("scale", StandardScaler())]), SIGNED_COLS),
        ("other", StandardScaler(), OTHER_COLS),
    ], verbose_feature_names_out=False)


class ClusterSimilarity(BaseEstimator, TransformerMixin):
    """KMeans on the (scaled) engagement features, then RBF similarity to each cluster
    center. Each output column = 'how much does this fight look like engagement type k'."""

    def __init__(self, n_clusters=8, gamma=0.1, max_fit_samples=20_000, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.max_fit_samples = max_fit_samples   # KMeans on a sample so it doesn't take forever
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X)
        if self.max_fit_samples and len(X) > self.max_fit_samples:
            rng = np.random.default_rng(self.random_state)
            X = X[rng.choice(len(X), self.max_fit_samples, replace=False)]
        self.kmeans_ = KMeans(self.n_clusters, n_init=10, random_state=self.random_state).fit(X)
        return self

    def predict(self, X):
        """which engagement type each row is closest to"""
        return self.kmeans_.predict(np.asarray(X))

    def transform(self, X):
        sims = rbf_kernel(np.asarray(X), self.kmeans_.cluster_centers_, gamma=self.gamma)
        index = X.index if isinstance(X, pd.DataFrame) else None
        return pd.DataFrame(sims, index=index, columns=self.get_feature_names_out())

    def get_feature_names_out(self, names=None):
        return np.array([f"cluster_{i}_similarity" for i in range(self.n_clusters)], dtype=object)


# ---------------------------------------------------------------------------
# Engagements -> players
# ---------------------------------------------------------------------------

def player_cheat_score(engagement_proba, player_ids):
    """Average cheater probability over a player's engagements = the expected % of their
    engagements that look cheater-like. One value per player (index = player_id)."""
    return pd.Series(np.asarray(engagement_proba, dtype=float)).groupby(np.asarray(player_ids)).mean()


def player_labels(y_engagements, player_ids):
    """Engagement labels -> one label per player (same index as player_cheat_score)."""
    return pd.Series(np.asarray(y_engagements)).groupby(np.asarray(player_ids)).first()


def precision_at_recall(y_true, score, target_recall=0.90):
    """Precision when the cutoff is set low enough to catch target_recall of the cheaters."""
    from sklearn.metrics import precision_recall_curve
    precision, recall, _ = precision_recall_curve(y_true, score)
    return precision[recall >= target_recall].max()


def best_f1(y_true, score):
    """Best F1 over every possible player cutoff (and that cutoff)."""
    from sklearn.metrics import precision_recall_curve
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    i = np.argmax(f1[:-1])
    return f1[i], thresholds[i]


def cutoff_for_recall(y_true, score, target_recall=0.90):
    """Highest player cutoff that still catches target_recall of the cheaters."""
    y_true = np.asarray(y_true)
    cheater_scores = np.sort(np.asarray(score)[y_true == 1])
    k = int(np.floor(len(cheater_scores) * (1 - target_recall) + 1e-9))   # cheaters we're allowed to miss
    return cheater_scores[k]


def _player_scorer(metric):
    """sklearn scorer that grades a model at the PLAYER level (X must still have player_id)."""
    def scorer(estimator, X, y):
        proba = estimator.predict_proba(X)[:, 1]
        score = player_cheat_score(proba, X["player_id"])
        y_p = player_labels(y, X["player_id"]).loc[score.index]
        return metric(y_p, score)
    return scorer


def player_scoring():
    from sklearn.metrics import average_precision_score, roc_auc_score
    return {
        "player_ap": _player_scorer(average_precision_score),
        "player_auc": _player_scorer(roc_auc_score),
        "player_best_f1": _player_scorer(lambda y, s: best_f1(y, s)[0]),
        "player_prec_at_90": _player_scorer(precision_at_recall),
        "engagement_auc": lambda est, X, y: roc_auc_score(y, est.predict_proba(X)[:, 1]),
    }


class PlayerFlagger(ClassifierMixin, BaseEstimator):
    """Engagement model + the player-level rule from Frame the Problem:
    flag a player when their % of cheater-like engagements is at least `player_threshold`.
    Players with any engagement in `rule_col` (out-of-bounds pitch) are always flagged."""

    def __init__(self, estimator=None, player_threshold=0.5, player_col="player_id",
                 rule_col="pitch_out_of_bounds"):
        self.estimator = estimator
        self.player_threshold = player_threshold
        self.player_col = player_col
        self.rule_col = rule_col

    def fit(self, X, y, **fit_params):
        self.estimator_ = clone(self.estimator).fit(X, y, **fit_params)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def cheat_score(self, X):
        """expected % of cheater-like engagements, one row per player (1.0 if the rule fires)"""
        score = player_cheat_score(self.predict_proba(X)[:, 1], X[self.player_col])
        if self.rule_col is not None:
            broke_rule = X[self.rule_col].groupby(X[self.player_col]).max().loc[score.index] > 0
            score[broke_rule.to_numpy()] = 1.0
        return score

    def predict_players(self, X):
        """1 = send this player to a PC check"""
        return (self.cheat_score(X) >= self.player_threshold).astype(int)

    def predict(self, X):
        # engagement rows get their player's decision, so sklearn tools still work
        flags = self.predict_players(X)
        return X[self.player_col].map(flags).to_numpy()
