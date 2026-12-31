"""The measurements of the post. One of them alone: python run.py pictures cnn moved"""
import sys

import browser
import changes
import checks
import deep
import digits
import speed
import spell
import towns

DO = {
    "checks": checks.checks,
    "pictures": digits.pictures,
    "rates": digits.rates,
    "best_rate": digits.best_rate,
    "filters": digits.filters,
    "ink_lost": digits.ink_lost,
    "depth": deep.depth,
    "depth_check": deep.depth_check,
    "depth_longer": deep.longer,
    "start_values": deep.start_values,
    "likeness": deep.likeness,
    "mississippi": spell.mississippi,
    "spell_path": spell.path,
    "tune": towns.tune,
    "compare": towns.compare,
    "dropout_tune": towns.dropout_tune,
    "dropout": towns.dropout,
    "padding": towns.padding,
    "padding_check": towns.padding_check,
    "more_names": towns.more_names,
    "seven_countries": towns.seven_countries,
    "longer": towns.longer,
    "mixed_letters": towns.mixed_letters,
    "who_is_right": towns.who_is_right,
    "votes": towns.votes,
    "compiled": speed.compiled,
    "browser": browser.browser,
    "changes": changes.changes,
    "other_starts": changes.other_starts,
}

if __name__ == "__main__":
    name, *rest = sys.argv[1:]
    DO[name](*[int(a) if a.isdigit() else a for a in rest])
