"""VL v0 regression checks. Run: python tests/test_vl.py"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, vl
GD = '''palette { dark #1B1B2F steel #E0E0E0 gold #FFCC00 }
box ground at (0, 400) size 1200x80 fill dark texture stripes 45 8 #1B1B2F #24243D
poly spike1 at (520, 370) size 30x30 fill steel
spike1 above ground gap 0 !
box player at (200, 370) size 30x30 fill gold state cube
ease windup = x^2 from -1 to 4
camera at 0s 1s linear { pan (-240, 0) }
anim player at 0.2s {
  move to (330, 310) 0.4s poly(2, -1)
  then move to (460, 370) 0.4s ease-in
}
'''
def test_parse_and_strict(): assert vl.check(vl.parse(GD)) == []
def test_windup_dip():
    f = vl.ease_fn(vl.parse(GD), "windup"); assert abs(min(f(t) for t in np.linspace(0, 1, 1001)) + 1 / 15) < 1e-3
    assert abs(f(0)) < 1e-9 and abs(f(1) - 1) < 1e-9
def test_jump_lands():
    s = vl.state_at(vl.parse(GD), 1.0)["player"]; assert abs(s["x"] - 220) < 1 and abs(s["y"] - 370) < 1
def test_broken_strict():
    assert any(e[0] == "error" for e in vl.check(vl.parse(GD.replace("(520, 370)", "(520, 300)"))))
def test_rejects():
    for src in ("box a at (0,0) fill nocolour", "a above b", "ease e = log(x) from -1 to 1", "blob x"):
        try: vl.parse(src); assert False, src
        except vl.VLError: pass
def test_render_colours():
    im = np.array(vl.render(vl.parse(GD), (1200, 480)).convert("RGB"))
    assert tuple(im[385, 215]) == (0xFF, 0xCC, 0x00) and tuple(im[395, 535]) == (0xE0, 0xE0, 0xE0)
if __name__ == "__main__":
    n = [k for k in dir() if k.startswith("test_")]; [globals()[k]() for k in n]; print(len(n), "pass")
def test_gradient():
    im = np.array(vl.render(vl.parse("box b at (0, 0) size 100x100 texture gradient linear 90 #000000 #FFFFFF"), (100, 100)).convert("RGB"))
    assert im[0, 50, 0] < 5 and im[99, 50, 0] > 250 and abs(int(im[50, 50, 0]) - 128) < 6
    im = np.array(vl.render(vl.parse("box b at (0, 0) size 100x100 texture gradient radial #FFFFFF #000000"), (100, 100)).convert("RGB"))
    assert im[50, 50, 0] > 250 and im[50, 0, 0] < 5
if __name__ == "__main__":
    n = [k for k in dir() if k.startswith("test_")]; [globals()[k]() for k in n]; print(len(n), "pass (incl. gradient)")
def test_opacity_blends():
    im = np.array(vl.render(vl.parse("box a at (0,0) size 10x10 fill #FFFFFF opacity 0"), (10, 10)).convert("RGB"))
    assert im[5, 5].max() == 0
    im = np.array(vl.render(vl.parse("box a at (0,0) size 10x10 fill #FFFFFF opacity 0.5"), (10, 10)).convert("RGB"))
    assert abs(int(im[5, 5, 0]) - 128) < 3
def test_unstarted_steps():
    sc = vl.parse("box a at (0,0) size 10x10 fill #FFFFFF\nanim a at 0s { fade in 1s then fade out 1s }")
    assert abs(vl.state_at(sc, 0.5)["a"]["opacity"] - 0.5) < 1e-6 and abs(vl.state_at(sc, 1.5)["a"]["opacity"] - 0.5) < 1e-6
    assert vl.state_at(vl.parse("box a at (0,0) size 10x10\nanim a at 2s 1s { fade in }"), 1.0)["a"]["opacity"] == 0
if __name__ == "__main__":
    n = [k for k in dir() if k.startswith("test_")]; [globals()[k]() for k in n]; print(len(n), "pass (incl. opacity/timeline)")
def test_negative_size_no_crash():
    vl.render(vl.parse("box a at (50,50) size -10x-5 fill #FFFFFF\nbox b at (0,0) size 0x10"), (100, 100))
if __name__ == "__main__":
    n = [k for k in dir() if k.startswith("test_")]; [globals()[k]() for k in n]; print(len(n), "pass (incl. negative size)")
def test_repeat_sugar():
    sc = vl.parse("repeat 4 step (30, 0) { box blk at (10, 50) size 30x30 fill #000000 stroke #FFFFFF }")
    assert [n for n in sc.order] == ["blk0", "blk1", "blk2", "blk3"] and sc.shapes["blk3"].x == 100 and sc.shapes["blk2"].stroke == "#FFFFFF"
if __name__ == "__main__":
    n = [k for k in dir() if k.startswith("test_")]; [globals()[k]() for k in n]; print(len(n), "pass (incl. repeat)")


def test_line_keeps_direction():
    sc = vl.parse("line up at (10, 50) size 40x-40 stroke #FFFFFF 3")
    im = vl.render(sc, size=(60, 60)).convert("L")
    assert im.getpixel((12, 48)) > 100 and im.getpixel((48, 12)) > 100 and im.getpixel((12, 12)) < 50
    assert 'y2="10.0"' in vl.to_svg(sc, size=(60, 60))

test_line_keeps_direction(); print("12 pass (incl. line direction)")
