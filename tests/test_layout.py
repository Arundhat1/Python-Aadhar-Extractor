from aadhar_extractor.layout import build_lines, parse_conf

def test_same_line_num_different_blocks_not_merged():
    d = {"text": ["A", "B"], "conf": ["90", "80"], "page_num": [1, 1], "block_num": [1, 2],
         "par_num": [1, 1], "line_num": [1, 1], "left": [0, 0], "top": [0, 50],
         "width": [5, 5], "height": [5, 5]}
    assert [l.text for l in build_lines(d)] == ["A", "B"]
def test_conf_parsing():
    assert parse_conf("-1") is None and parse_conf("96.5") == 96.5 and parse_conf(None) is None
