"""图 4 统一使用四种 Mask 条件，回归与敏感度使用相同的分组。"""

from scripts.paper import PAPER_DATA

TABLES = PAPER_DATA / "figure4"
GROUPS = ("c1", "low")
PHASES = ("Exploration", "Choice")
PANELS = ("a_visit_history", "b_belief_entropy")
VISITS = ("left_less", "equal", "right_less")
