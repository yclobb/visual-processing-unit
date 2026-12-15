# Where to look next

A looker can only inspect a few spots per frame in detail. This search picks them. It merges two ideas: KR-UCT (nearby spots
share what they learn) and a coarse-to-fine tree of parts. The design is in `docs/design.md` under "Foveation".

- `vpu_attention/searcher.py`: the search
- `vpu_attention/toy.py`: a small made-up world to test it in, with greedy and random lookers to compare against
- `tests/test_searcher.py`: the formulas against values worked out by hand
- `bench.py`: tunes each looker on training seeds, then scores it on 30 fresh ones

What we learned: sharing between neighbouring spots is what helps. Planning several looks ahead added nothing.

## Use

```python
s = AttentionSearcher(items, Config())       # items: Item(id, pos, parent, scale, children)
s.focus({"ball": 2.0})                       # task relevance from Claude, sticky
s.begin_frame(priors, budget=B)              # priors: periphery surprise + label entropy per item
while (a := s.next_look()) is not None:
    reward = look(a)                         # uncertainty drop x relevance - cost
    s.report(a, reward, uncertain=...)       # surprised/uncertain -> its parts join the menu
```
