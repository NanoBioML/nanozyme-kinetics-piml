"""Minimal deterministic and order-invariance checks; does NOT execute ML analysis."""
import importlib.util
from pathlib import Path
import sys

script = Path(__file__).resolve().parent / 'BJNANO_PIML_round4_tie_stable.py'
spec = importlib.util.spec_from_file_location('nanozyme_tie_stable', script)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

pairs = [(1.5, -2.2032052541), (1.0, -2.2032052540), (0.9, -2.20321)]
a = module.choose_ea_from_inner_cv_scores(pairs)
b = module.choose_ea_from_inner_cv_scores(list(reversed(pairs)))
assert a == b and a[0] == 1.0, (a, b)
assert a[3] == [1.0, 1.5], a
c = module.choose_ea_from_inner_cv_scores([(0.1, 0.2), (0.8, 0.23)])
assert c[0] == 0.8, c
d = module.choose_ea_from_inner_cv_scores([(0.1, float('nan'))])
assert d[0] == module.EA_DEFAULT_EV and not d[3], d
print('PASS: tied Ea selection is deterministic, order-independent and uses 1e-8 absolute R² tolerance.')
