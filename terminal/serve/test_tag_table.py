"""The tag checks of frontend.py look for all tags of a table at once.  They must give what one `in` / `replace` / alternation per tag gave: with the
2,048 control tokens of Muse Glimmer that took 0.12 s per turn of a 78K-token conversation, and 0.4 s when the text contained one of them."""
import random
import re
import unittest

from serve import frontend as fe

CONTROLS = {
    "default": [],
    "chatml": ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "[INST]", "x", "<|im_start|>assistant"],      # one letter, and one tag inside another
    "thousands": ["<|begin_of_text|>", "<|header_start|>", "<|eot|>"] + [f"<|reserved_special_token_{i}|>" for i in range(2045)],
}


def naive_mark(text, tags):
    for tag, mark in tags.items():
        text = text.replace(tag, mark)
    return text


def naive_unmark(prompt, tags):
    marks = {v: k for k, v in tags.items()}
    out, spans, pos, n = [], [], 0, 0
    for m in re.finditer("|".join(map(re.escape, marks)), prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group()]
        spans.append((n, n + len(tag)))
        out.append(tag)
        n += len(tag)
        pos = m.end()
    return "".join(out) + prompt[pos:], spans


class TagTable(unittest.TestCase):
    def test_same_result_as_one_search_per_tag(self):
        rnd = random.Random(20261223)
        for name, controls in CONTROLS.items():
            tags = fe.literal_tags(controls)
            pool = rnd.sample(list(tags), min(12, len(tags))) + ["<|", "|>", "<", "</", "<think", "tool_call>", " ", "\n", "é", "日本", "[INST", "<|reserved_special_token_",
                                                                  "<|im_", "start|>", "\U000F0E01"]
            for _ in range(600 if name == "thousands" else 3000):
                text = "".join(rnd.choice(pool) for _ in range(rnd.randrange(9)))
                with self.subTest(table=name, text=text):
                    self.assertEqual(fe._has_tag(text, tags), any(t in text for t in tags))
                    marked = fe._mark(text, tags)
                    self.assertEqual(marked, naive_mark(text, tags))
                    self.assertEqual(fe.unmark_think_literals(marked, tags), naive_unmark(marked, tags))

    def test_a_table_without_tags_finds_nothing(self):
        self.assertFalse(fe._has_tag("<think> text", {}))
        self.assertEqual(fe._mark("<think>", {}), "<think>")
        self.assertEqual(fe.unmark_think_literals("<think>", {}), ("<think>", []))

    def test_a_changed_table_is_read_again(self):
        tags = {"<a>": "\U000F0E10"}
        self.assertFalse(fe._has_tag("<b>", tags))
        tags["<b>"] = "\U000F0E11"
        self.assertTrue(fe._has_tag("<b>", tags))
        self.assertEqual(fe._mark("<a><b>", tags), "\U000F0E10\U000F0E11")
        tags["<b>"] = "\U000F0E12"                               # the same number of tags: only their contents tell
        self.assertEqual(fe.unmark_think_literals(fe._mark("<b>", tags), tags), ("<b>", [(0, 3)]))
        tags["<c>"] = tags.pop("<a>")
        messages = [{"role": r, "content": "<a><c>"} for r in ("user", "tool", "assistant")]
        self.assertEqual([m["content"] for m in fe.mark_think_literals(messages, None, tags)[0]], ["<a>\U000F0E10"] * 3)

    def test_a_table_in_another_order_is_read_again(self):
        tags = {"ab": "\U000F0E10", "abc": "\U000F0E11"}
        self.assertEqual(fe._mark("abc", tags), "\U000F0E10c")
        tags["ab"] = tags.pop("ab")
        self.assertEqual(fe._mark("abc", tags), "\U000F0E11")

    def test_a_tag_that_starts_inside_a_failed_match(self):
        tags = {"aab": "\U000F0E10"}
        self.assertTrue(fe._has_tag("aaab", tags))
        self.assertEqual(fe._mark("aaab", tags), "a\U000F0E10")

    def test_a_tag_that_holds_a_mark(self):
        tags = fe.literal_tags(["abc", "\U000F0E10x"])
        self.assertEqual(fe._mark("abcx", tags), naive_mark("abcx", tags))


if __name__ == "__main__":
    unittest.main()
