"""Cold open (51 s) built with the voiceover-video-sync skill. Run from this folder: python3 gen.py"""
import glob, json, os, sys
P = sorted(glob.glob(os.path.expanduser("~/.claude/plugins/synced/*/voiceover-video-sync")))[0]
sys.path.insert(0, P + "/scripts")
from scenes_lib import *
import paper_kit as pk

HERE = os.path.dirname(os.path.abspath(__file__))
W = [{"word": x["w"], "start": x["s"], "end": x["e"]} for x in json.load(open(HERE + "/../audio/cold-open-test.words.json"))]
D = round(W[-1]["end"] + 0.4, 2)
c = lambda phrase, off=0.0, after=0.0: cue(W, phrase, after, off)
setup(P, footer="Coherent (COHR) · Not investment advice", kicker_txt="Coherent", brand="derek-sky", prestage=False)

INK, MUTE, RED, BLUE, GOLDP = pk.INK, pk.MUTE, pk.RED, pk.BLUE, pk.GOLD


def ab(x, y, inner, at, an="up", style="", until=None, d=0.5, w=None):
    u = f' data-until="{until}"' if until is not None else ""
    ws = f"width:{w}px;" if w else ""
    return f'<div class="ab" style="left:{x}px;top:{y}px;{ws}{style}" data-at="{at}" data-an="{an}" data-d="{d}"{u}>{inner}</div>'


# ---------------------------------------------------------------- 1. the deal (0 - 12.2)
cut = c("Coherent makes", -0.35)
s1 = paper(
    f'<div class="ab" style="left:0;top:0;width:1800px;height:840px" data-at="0.05" data-an="fade" data-until="{cut}">'
    + ab(0, 70, '<div class="pcap" style="font-size:36px;letter-spacing:.3em">March 2026</div>', c("March"), "fade", "text-align:center", w=1800)
    + ab(0, 140, '<div class="slab" style="font-size:190px">NVIDIA</div>', c("NVIDIA"), "up", "text-align:center", w=1800)
    + ab(0, 345, '<div class="pcap" style="font-size:32px">A company built on silicon chips</div>', c("a company built"), "fade", "text-align:center", w=1800)
    + ab(0, 420, f'<div class="slab" style="font-size:230px;color:{BLUE}">$2 billion</div>', c("two billion"), "stamp", "text-align:center", w=1800)
    + ab(0, 680, '<div class="slab" style="font-size:100px">into Coherent</div>', c("into a company"), "up", "text-align:center", w=1800)
    + '</div>'
    + ab(0, 150, '<div class="slab" style="font-size:100px;line-height:1.15;text-transform:none">Coherent makes something<br>silicon is terrible at.</div>',
         c("Coherent makes"), "up", "text-align:center", w=1800)
    + ab(0, 440, f'<div class="slab" style="font-size:280px;color:{GOLDP}">Light.</div>', c("Light"), "stamp", "text-align:center", w=1800))

# ---------------------------------------------------------------- 2. one bit on copper: the three.js clip (12.3 - 22.9)
t2 = c("This is one bit")
n2 = len(glob.glob(HERE + "/fr/*.jpg"))
s2 = (f'<div data-tex="cream" style="width:1920px;height:1080px;margin:-40px;position:relative;flex:none;background:#EFE6D2">'
      f'<img data-seq="{HERE}/fr" data-fps="30" data-st="{t2}" data-n="{n2}" style="position:absolute;left:0;top:0;width:1920px;height:1080px"></div>')

# ---------------------------------------------------------------- 3. the gap (22.9 - 29.5)
t3 = c("And at turning")
s3 = paper(
    ab(90, 80, '<div class="slab" style="font-size:80px;text-transform:none">Turning electricity into light</div>', t3 + 0.1, "left")
    + ab(90, 190, '<div class="pcap" style="font-size:28px">Light out, for the same electricity in</div>', t3 + 0.4, "fade")
    + ab(90, 300, '<div class="slab" style="font-size:46px;text-transform:none">A crystal that can</div>', t3 + 0.8, "fade")
    + ab(90, 368, f'<div style="width:1620px;height:120px;background:{GOLDP};border-radius:10px"></div>', t3 + 0.8, "growx", d=1.1)
    + ab(90, 545, '<div class="slab" style="font-size:46px;text-transform:none">Silicon</div>', c("silicon is tens"), "fade")
    + ab(90, 613, f'<div style="width:3px;height:120px;background:{INK}"></div>', c("silicon is tens"), "fade")
    + f'<div class="ab" style="left:0;top:0">{hand_circle(92, 673, 78, 92, c("tens of thousands", 0.2), color=RED)}</div>'
    + ab(230, 625, f'<div class="slab" style="font-size:80px;color:{RED};text-transform:none">Tens of thousands of times worse</div>', c("tens of thousands"), "up"),
    note="SCHEMATIC · SILICON'S BAR IS DRAWN WIDER THAN TRUE SCALE")

# ---------------------------------------------------------------- helper: a numbered question
def q(n, text, y, at):
    return ab(150, y, f'<div style="display:flex;align-items:center;gap:44px"><div class="mono" style="width:130px;height:130px;border-radius:50%;background:{GOLD};color:#2A2108;'
                      f'font-size:76px;font-weight:700;display:flex;align-items:center;justify-content:center;flex:none">{n}</div>'
                      f'<div style="font-size:70px;font-weight:700;line-height:1.15">{text}</div></div>', at, "left")

# ---------------------------------------------------------------- 4. the receipt (29.7 - 44.4)
t4 = c("Last quarter"); tq = c("So two questions")
falls = [-0.8, -7.4, -8.0, -13.0]
f0 = c("Its stock")
s4 = desk(
    f'<div class="ab" style="left:0;top:0;width:1800px;height:780px" data-at="{t4}" data-an="fade" data-d="0.1" data-until="{round(tq - 0.4, 2)}">'
    + headline("Coherent", "COHR", acc("+$2.09", LIME) + " Earned, " + acc("&minus;$4.30", BADD) + " Cash", "Per share &middot; quarter ended September 2026", t4 + 0.1)
    + stat_block(70, 220, "+$2.09", "Earned per share", c("two dollars and nine"), color=LIME, note="Adjusted. Official (GAAP): $1.90", w=620, size=120)
    + stat_block(70, 500, "&minus;$4.30", "Cash, per share", c("four dollars thirty"), color=BADD, note="More cash went out than came in", w=620, size=120)
    + ab(820, 200, f'<div class="trk" style="font-size:24px;color:{SOFTD}">Stock, the day after each<br>of its last four earnings reports</div>', f0, "fade")
    + signed_bars(falls, ["", "", "", ""], [f0 + 0.6, f0 + 1.3, f0 + 2.0, f0 + 2.7], x=860, base=320, w=860, scale=24,
                  fmt=lambda v: f"&minus;{abs(v)}%", zero_label=" ")
    + ab(820, 700, '<div class="pillg" style="font-size:26px">Chief executive &middot; November</div>', c("That's the chief"), "pop")
    + '</div>'
    + ab(150, 110, f'<div class="trk" style="font-size:34px;color:{SOFTD}">Two questions</div>', tq, "fade")
    + q(1, "Why can&rsquo;t silicon do this?", 250, c("Why can't"))
    + q(2, "If this part is so scarce,<br>where&rsquo;s the money?", 480, c("And if this part")),
    source="SOURCES: COHERENT FIRST-QUARTER FISCAL 2027 RELEASE · DAILY CLOSING PRICES")

spec("00-cold", "Cold open", [
    DK(0.05, end(t2), "NVIDIA put $2 billion into Coherent", "<style>#win{background:#EFE6D2 !important}</style>" + s1),
    DK(t2 - 0.1, end(t3), "One bit on copper wire", s2),
    DK(t3, end(t4), "Silicon is a bad lamp", s3),
    DK(t4, D, "Earnings up, cash out, two questions", s4),
])
print("duration", D)
