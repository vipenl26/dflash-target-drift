"""scripts/project_page_example.py: round splitting and per-token text on toy inputs (no model files)."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import project_page_example as P

# Toy byte vocabulary. The euro sign (e2 82 ac) is split over tokens 3 and 4. Token 9 is the stop token.
VOCAB = {1: b'A', 2: b'b', 3: b' \xe2\x82', 4: b'\xac', 5: b'5', 6: b'!', 7: b'x', 8: b'y', 9: b''}


def decode(ids):
    return b''.join(VOCAB[i] for i in ids).decode('utf-8', errors='replace')


def test_token_texts_puts_split_character_on_completing_token():
    texts = P.token_texts([1, 2, 3, 4, 5], decode)
    assert texts == ['A', 'b', '', ' €', '5']
    assert ''.join(texts) == decode([1, 2, 3, 4, 5])


def test_split_rounds_prefill_and_cut_last_round():
    # 1 prefill token + rounds of 2, 3, 4 = 10 tokens; the stop cut keeps 8 (2 tokens cut from the last round).
    assert P.split_rounds(8, [2, 3, 4]) == [(1, 2), (3, 5), (6, 9)]
    assert P.split_rounds(10, [2, 3, 4]) == [(1, 2), (3, 5), (6, 9)]  # no cut
    with pytest.raises(ValueError):
        P.split_rounds(6, [2, 3, 4])  # last round would keep no token
    with pytest.raises(ValueError):
        P.split_rounds(11, [2, 3, 4])  # more tokens than the rounds committed
    with pytest.raises(ValueError):
        P.split_rounds(3, [])


def test_round_tokens_own_flags_and_stop():
    ids = [1, 2, 3, 4, 5, 6, 7, 9]  # prefill 'A'; rounds [b, half euro], [rest of euro, 5, !], [x, stop, 2 cut]
    first, rounds = P.round_tokens(ids, [2, 3, 4], decode, stop=9)
    assert first == {'t': 'A', 'own': True}
    assert rounds == [
        [{'t': 'b', 'own': False}, {'t': '', 'own': True}],
        [{'t': ' €', 'own': False}, {'t': '5', 'own': False}, {'t': '!', 'own': True}],
        [{'t': 'x', 'own': False}, {'t': '', 'own': False, 'end': True}],  # own token was cut after the stop
    ]
    assert first['t'] + ''.join(t['t'] for r in rounds for t in r) == decode(ids)
