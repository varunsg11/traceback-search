# Tests written with help from Claude (AI assistant).
from tbsearch import tbparse

PLAIN = """I get this error:

```
Traceback (most recent call last):
  File "/home/me/proj/run.py", line 12, in <module>
    df.groupby("a").agg(f)
  File "/home/me/.venv/lib/python3.11/site-packages/pandas/core/groupby/generic.py", line 1432, in aggregate
    result = op.agg()
             ^^^^^^^^
  File "/home/me/.venv/lib/python3.11/site-packages/pandas/core/apply.py", line 190, in agg
    return self.agg_dict_like()
ValueError: No objects to concatenate
```
"""

CHAINED = """Traceback (most recent call last):
  File "C:\\\\Users\\\\x\\\\anaconda3\\\\lib\\\\site-packages\\\\pandas\\\\core\\\\indexes\\\\base.py", line 3802, in get_loc
    return self._engine.get_loc(casted_key)
KeyError: 'b'

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
  File "C:\\\\Users\\\\x\\\\anaconda3\\\\lib\\\\site-packages\\\\pandas\\\\core\\\\frame.py", line 3807, in __getitem__
    indexer = self.columns.get_loc(key)
KeyError: 'b'
"""

IPYTHON_OLD = """---------------------------------------------------------------------------
AttributeError                            Traceback (most recent call last)
<ipython-input-3-6a1d2c0c2c43> in <module>
----> 1 df.foo()

~/anaconda3/lib/python3.7/site-packages/pandas/core/generic.py in __getattr__(self, name)
   5065             if self._info_axis._can_hold_identifiers_and_holds_name(name):
   5066                 return self[name]
-> 5067             return object.__getattribute__(self, name)
   5068

AttributeError: 'DataFrame' object has no attribute 'foo'
"""

IPYTHON_NEW = """AttributeError                            Traceback (most recent call last)
Cell In[3], line 1
----> 1 df.foo()

File ~/miniconda3/lib/python3.11/site-packages/pandas/core/generic.py:5989, in NDFrame.__getattr__(self, name)
   5982 if (
   5983     name not in self._internal_names_set
-> 5989     return object.__getattribute__(self, name)

AttributeError: 'DataFrame' object has no attribute 'foo'
"""

QUOTED = """> Traceback (most recent call last):
>   File "/usr/lib/python3.10/asyncio/base_events.py", line 646, in run_until_complete
>     return future.result()
> RuntimeError: Event loop is closed
"""

ANSI = ("\x1b[0;31m---------------------------------------------------------------------------\x1b[0m\n"
        "\x1b[0;31mKeyError\x1b[0m                                  Traceback (most recent call last)\n"
        "File \x1b[0;32m~/env/lib/python3.12/site-packages/pandas/core/frame.py:4102\x1b[0m, in \x1b[0;36mDataFrame.__getitem__\x1b[0;34m(self, key)\x1b[0m\n"
        "\x1b[0;31mKeyError\x1b[0m: 'x'\n")


def test_plain_traceback():
    segs = tbparse.extract(PLAIN)
    assert len(segs) == 1
    s = segs[0]
    assert s.exc_type == "ValueError" and s.message == "No objects to concatenate"
    assert [f.func for f in s.frames] == ["<module>", "aggregate", "agg"]
    tbparse.normalize(segs)
    assert [f.kind for f in s.frames] == ["user", "lib", "lib"]
    assert s.frames[1].module == "pandas.core.groupby.generic"
    assert s.frames[2].key == "pandas.core.apply:agg"


def test_chained_with_windows_paths():
    segs = tbparse.extract(CHAINED)
    assert len(segs) == 2
    assert segs[0].chained is None and segs[1].chained == "cause"
    tbparse.normalize(segs)
    assert segs[0].frames[0].module == "pandas.core.indexes.base"
    assert segs[1].frames[0].kind == "user"
    assert segs[1].frames[1].key == "pandas.core.frame:__getitem__"


def test_ipython_old_style():
    segs = tbparse.extract(IPYTHON_OLD)
    assert len(segs) == 1
    s = segs[0]
    assert s.style == "ipython" and s.exc_type == "AttributeError"
    assert "no attribute" in s.message
    tbparse.normalize(segs)
    assert [f.kind for f in s.frames] == ["user", "lib"]
    assert s.frames[1].key == "pandas.core.generic:__getattr__"


def test_ipython_new_style_matches_old_style_key():
    segs = tbparse.extract(IPYTHON_NEW)
    tbparse.normalize(segs)
    assert segs[0].frames[-1].key == "pandas.core.generic:__getattr__"
    assert segs[0].frames[0].kind == "user"


def test_quoted_reply_and_stdlib():
    segs = tbparse.extract(QUOTED)
    tbparse.normalize(segs)
    assert segs[0].exc_type == "RuntimeError"
    assert segs[0].frames[0].kind == "stdlib"
    assert segs[0].frames[0].module == "asyncio.base_events"


def test_ansi_codes_are_stripped():
    segs = tbparse.extract(ANSI)
    tbparse.normalize(segs)
    assert segs[0].exc_type == "KeyError"
    assert segs[0].frames[0].key == "pandas.core.frame:__getitem__"


def test_no_traceback():
    assert tbparse.extract("Just a question about the docs.") == []


def test_source_checkout_uses_known_packages():
    mod, kind = tbparse.module_from_path("/home/dev/pandas/pandas/core/frame.py", frozenset({"pandas"}))
    assert (mod, kind) == ("pandas.core.frame", "lib")
    assert tbparse.module_from_path("/home/dev/myproj/run.py")[1] == "user"
    assert tbparse.module_from_path("<frozen importlib._bootstrap>") == ("importlib._bootstrap", "stdlib")


def test_real_world_path_forms():
    # Redacted prefix (seen in pandas issues) must still be read as site-packages.
    assert tbparse.module_from_path("<...>/venv/lib/python3.13/site-packages/pandas/io/excel/_base.py") == \
        ("pandas.io.excel._base", "lib")
    # Relative Cython path printed by compiled extensions.
    assert tbparse.module_from_path("pandas/_libs/testing.pyx", frozenset({"pandas"})) == \
        ("pandas._libs.testing", "lib")
    assert tbparse.module_from_path("<stdin>") == ("", "user")


def test_message_tokens_drop_values():
    toks = tbparse.message_tokens("index 7 is out of bounds for axis 0 with size 3 at 0x7f3a2b")
    assert "index" in toks and "bounds" in toks and "7" not in toks


def test_duplicate_segments_are_removed():
    assert len(tbparse.extract(PLAIN + "\n" + PLAIN)) == 1


def test_roundtrip_dict():
    segs = tbparse.extract(PLAIN)
    tbparse.normalize(segs)
    again = tbparse.Segment.from_dict(segs[0].to_dict())
    assert again.frames[2].key == segs[0].frames[2].key
