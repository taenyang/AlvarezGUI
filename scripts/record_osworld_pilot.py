"""Small original, offline GUI demonstrations on disposable OSWorld desktop clones.

No benchmark prompts, example files, accounts or model calls. Only setup and read-only
checks use guest helpers. The desktop controller executes GUI inputs, and the local
verifier assigns the terminal label based on the resulting state.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.parse import unquote, urlsplit
import uuid

from PIL import Image, ImageDraw, ImageOps, ImageChops
from alvarezgui.action import validate_action
from alvarezgui.config import Settings
from alvarezgui.node_agent.factory import runtime_from_settings
from alvarezgui.node_agent.osworld import OsworldRuntime

FMT = 'desktop-action-v1'
HOME = '/home/user/Desktop/'
CODE = 'orchid-7259'


def key(*keys):
    return dict(type='hotkey', keys=list(keys))


def text(value):
    return dict(type='text', text=value)


def click(x, y):
    return dict(type='tap', x=x, y=y)


ENTER = dict(type='enter')
SAVE = key('ctrl', 's')
FIRST = key('ctrl', 'home')
ALL = key('ctrl', 'a')
CASES = {
    'os': ('project-folder', 'In the open Workshop folder, create an empty subfolder called Sprint Notes.',
           [key('ctrl', 'shift', 'n'), text('Sprint Notes'), ENTER]),
    'libreoffice_writer': ('bold-heading', 'In Harbor.docx, make just the first line bold, leaving the other paragraphs unchanged. Save the document.',
                           [FIRST, key('shift', 'end'), key('ctrl', 'b'), SAVE]),
    'libreoffice_calc': ('line-total', 'In Stock.xlsx, enter a formula in D2 that multiplies the quantity in B2 by the unit price in C2. Save the workbook.',
                         [FIRST, key('right'), key('right'), key('right'), key('down'), text('=B2*C2'), ENTER, SAVE]),
    'libreoffice_impress': ('present-first', 'In Impress, start the Field Guide presentation from the beginning, then advance to the second slide and leave it displayed full screen.',
                            [key('f5'), key('right')]),
    'vs_code': ('sort-lines', 'Sort all entries in Trails.txt in ascending alphabetical order using VS Code and save the file.',
                [ALL, key('ctrl', 'shift', 'p'), text('Sort Lines Ascending'), ENTER, SAVE]),
    'chrome': ('reserve-slot', 'On the local studio booking form, select the afternoon session, enter the team name Maple Lab and confirm the booking.',
               [click(450, 484), click(481, 568), text('Maple Lab'), click(481, 651)]),
    'chrome_board': ('dispatch-board', 'On the local dispatch board, drag the Indigo card to Ready. Double-click it to open its details. Scroll to the bottom and use the context menu on the delivery note to flag it for review.',
                     [dict(type='swipe', x1=333, y1=414, x2=665, y2=414, duration_ms=800),
                      dict(type='double_click', x=665, y=414), dict(type='scroll', x=661, y=638, dy=9),
                      dict(type='right_click', x=497, y=773), click(505, 661)]),
    'multi_apps': ('copy-reference', 'Copy the dispatch code from Dispatch.txt in Text Editor into the empty Reference.txt in VS Code. Save the file.',
                   [ALL, key('ctrl', 'c'), key('alt', 'tab'), key('ctrl', 'v'), SAVE]),
    'gimp': ('invert-card', 'Invert the colors of the open Signal.png in GIMP and overwrite the original PNG.',
             [text('/'), text('Invert'), key('down'), ENTER, text('/'), text('Overwrite'), ENTER]),
    'vlc': ('codec-details', 'In VLC, open the codec information for the current test clip and leave the codec details visible.',
            [key('ctrl', 'j')]),
    'thunderbird': ('message-source', 'In Thunderbird, open the raw message source of the local Workshop invitation and leave it visible.',
                    [key('ctrl', 'u')]),
}


def fixtures(out):
    from docx import Document
    from openpyxl import Workbook
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    import imageio_ffmpeg
    import subprocess
    out.mkdir(exist_ok=False)
    doc = Document()
    for line in ['Harbor checklist', 'Check the tide table.', 'Pack the blue rope.']:
        doc.add_paragraph(line)
    doc.save(out / 'Harbor.docx')
    wb = Workbook()
    wb.active.append(['Supply', 'Quantity', 'Unit price', 'Total'])
    wb.active.append(['Pencils', 7, 13])
    wb.active.append(['Folders', 4, 18])
    wb.save(out / 'Stock.xlsx')
    slides = Presentation()
    for title, color in [('Field Guide', '174161'), ('Marsh birds', '146841'), ('Forest trails', '69351D')]:
        slide = slides.slides.add_slide(slides.slide_layouts[0])
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = RGBColor.from_string(color)
        slide.shapes.title.text = title
        slide.shapes.title.text_frame.paragraphs[0].runs[0].font.color.rgb = RGBColor.from_string('FFFFFF')
    slides.save(out / 'Field Guide.pptx')
    (out / 'Trails.txt').write_text('Willow\nCedar\nJuniper\nAspen\n')
    (out / 'Dispatch.txt').write_text(CODE)
    (out / 'Reference.txt').write_text('')
    image = Image.new('RGB', (720, 420), '#083055')
    draw = ImageDraw.Draw(image)
    draw.rectangle((66, 65, 370, 336), fill='#ffe858')
    draw.ellipse((285, 95, 627, 391), fill='#f45839')
    image.save(out / 'Signal.png')
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-f', 'lavfi', '-i',
                    'testsrc2=size=640x360:rate=12', '-t', '90', '-an', '-c:v', 'libx264', '-crf', '32',
                    str(out / 'Pattern.mp4')], check=True)
    (out / 'Workshop.eml').write_text('From: Studio <studio@example.invalid>\nTo: Lab <lab@example.invalid>\nSubject: Workshop invitation\nDate: Thu, 20 Aug 2026 10:20:00 +0000\nContent-Type: text/plain; charset=utf-8\n\nThe design workshop starts at ten in the library.\n')
    (out / 'Studio.html').write_text('''<!doctype html><title>Studio booking</title><style>
body{background:#eaf1fc;color:#184363;font:26px sans-serif;margin:0}main{margin:240px auto;width:600px;background:white;border-radius:20px;padding:35px}h1{font-size:40px;margin:0 0 24px}label{display:inline-block;margin:20px 22px 20px 0}input[type=radio]{width:22px;height:22px}input[type=text],button{display:block;font-size:26px;padding:16px;width:560px;margin:24px 0;border:1px solid #28689c;border-radius:8px}button{background:#145288;color:white;width:594px}</style>
<main><h1>Studio booking</h1>Session<br><label><input type=radio name=s value=Morning> Morning</label><label><input type=radio name=s value=Afternoon> Afternoon</label><input id=team type=text placeholder="Team name"><button onclick="let slot=document.querySelector('input:checked'); if(slot&&team.value){document.title='Booked '+team.value+' '+slot.value;document.querySelector('main').textContent=document.title}">Confirm booking</button></main>''')


def board_fixture(out):
    (out / 'Dispatch.html').write_text("""<!doctype html><title>Dispatch board</title>
<style>body{margin:0;font:26px sans-serif;color:#17325f;background:#eef5fa;text-align:center;user-select:none}
h1{margin:0;padding:48px}section{position:absolute;top:190px;left:calc(50% - 560px);width:1120px;display:flex;justify-content:space-between}
article{width:458px;border:2px dashed #759abc;border-radius:15px;padding:24px 14px;height:260px;background:white}
#card,button{font:26px sans-serif;color:white;background:#403dad;border-radius:12px;padding:28px;margin:22px;cursor:pointer}
#details{height:1500px}#note{position:absolute;top:1430px;left:calc(50% - 330px);width:600px;padding:30px;background:#ffde90}
#menu{position:absolute;top:1310px;left:calc(50% - 220px);width:400px;margin:0;border:0;background:#176552}</style>
<h1>Dispatch board</h1>Move cards between columns. Double-click a ready card for details.
<section><article>Pending<div id=card>Indigo</div></article><article id=ready>Ready</article></section>
<div id=details hidden><h2 style="padding-top:380px">Indigo &middot; Delivery details</h2>Scroll down to review the delivery note.
<div id=note>Delivery note: use the side entrance</div><button id=menu hidden>Flag for review</button></div>
<script>let held=false;card.onmousedown=e=>{if(e.button===0)held=true};
window.onmouseup=e=>{if(held && e.target===ready){ready.append(card);document.title='Indigo ready'}held=false};
card.ondblclick=()=>{if(card.parentElement===ready){details.hidden=false;document.title='Indigo details'}};
note.oncontextmenu=e=>{e.preventDefault();menu.hidden=false};menu.onclick=()=>{note.textContent=document.title='Indigo flagged for review';menu.hidden=true};</script>""")


class Capture:
    def __init__(self, runtime, sid, folder):
        self.r, self.sid, self.folder = runtime, sid, folder

    def cmd(self, *args):
        return self.r._command(self.sid, list(args))

    def windows(self):
        return self.cmd('wmctrl', '-lx')

    def launch(self, args, match, settle=2):
        self.r._post(self.sid, '/setup/launch', {'command': args, 'shell': False})
        deadline = time.monotonic() + 55
        while time.monotonic() < deadline:
            matches = [line for line in self.windows().splitlines() if match.lower() in line.lower()]
            if matches:
                window = matches[-1].split()[0]
                self.cmd('wmctrl', '-ia', window)
                time.sleep(settle)
                return
            time.sleep(.6)
        raise RuntimeError('window not ready: ' + match + ' ' + self.windows()[:320])

    def setup(self, domain, assets):
        self.r._disable_key_autorepeat(self.sid)
        def put(name):
            self.r._upload(self.sid, HOME + name, assets / name)
            return HOME + name
        if domain == 'os':
            self.cmd('mkdir', HOME + 'Workshop')
            self.launch(['nautilus', HOME + 'Workshop'], 'Workshop')
        elif domain.startswith('libreoffice_'):
            name = {'libreoffice_writer': 'Harbor.docx', 'libreoffice_calc': 'Stock.xlsx',
                    'libreoffice_impress': 'Field Guide.pptx'}[domain]
            self.launch(['libreoffice', put(name)], name, 4)
        elif domain == 'vs_code':
            self.launch(['code', put('Trails.txt')], 'Trails.txt', 4)
        elif domain == 'multi_apps':
            self.launch(['code', put('Reference.txt')], 'Reference.txt', 4)
            self.launch(['gedit', put('Dispatch.txt')], 'Dispatch.txt')
        elif domain == 'chrome_board':
            self.launch(['google-chrome', '--no-first-run', '--start-maximized', 'file://' + put('Dispatch.html')], 'Dispatch board')
        elif domain == 'chrome':
            self.launch(['google-chrome', '--no-first-run', '--start-maximized', 'file://' + put('Studio.html')], 'Studio booking')
        elif domain == 'vlc':
            self.launch(['vlc', '--no-audio', '--no-video-title-show', put('Pattern.mp4')], 'Pattern.mp4')
        elif domain == 'thunderbird':
            self.launch(['thunderbird', '-offline', '-file', put('Workshop.eml')], 'Workshop invitation', 3)
        elif domain == 'gimp':
            self.launch(['gimp', put('Signal.png')], 'Signal', 3)
        else:
            raise ValueError(domain)

    def check(self, domain, assets, frame):
        def data(name):
            return self.r._guest_file(self.sid, HOME + name)
        if domain == 'os':
            return self.cmd('find', HOME+'Workshop', '-mindepth', '1', '-printf', '%y:%P').strip() == 'd:Sprint Notes'
        if domain == 'libreoffice_writer':
            from docx import Document
            doc = Document(io.BytesIO(data('Harbor.docx')))
            return ([p.text for p in doc.paragraphs] == [p.text for p in Document(assets/'Harbor.docx').paragraphs]
                    and all(bool(r.bold) == (i == 0) for i, p in enumerate(doc.paragraphs) for r in p.runs if r.text))
        if domain == 'libreoffice_calc':
            from openpyxl import load_workbook
            blob = data('Stock.xlsx')
            sheet = load_workbook(io.BytesIO(blob)).active
            value = load_workbook(io.BytesIO(blob), data_only=True).active['D2'].value
            (self.folder/'check.json').write_text(json.dumps([list(sheet.values), value]))
            return (sheet['D2'].value == '=B2*C2' and value == 91 and
                    all(c.value == sheet[c.coordinate].value for row in load_workbook(assets/'Stock.xlsx').active for c in row if c.coordinate != 'D2'))
        if domain == 'vs_code':
            return data('Trails.txt').decode().splitlines() == sorted((assets/'Trails.txt').read_text().splitlines())
        if domain == 'multi_apps':
            return data('Reference.txt').decode().strip() == CODE and data('Dispatch.txt').decode() == CODE
        if domain == 'chrome_board':
            return 'Indigo flagged for review' in self.windows()
        if domain == 'chrome':
            return 'Booked Maple Lab Afternoon' in self.windows()
        if domain == 'libreoffice_impress':
            with Image.open(frame) as im:
                return sum(n for n, rgb in im.convert('RGB').getcolors(1<<24) if rgb == (20,104,65)) > im.width*im.height*.6
        if domain == 'gimp':
            with Image.open(assets/'Signal.png') as im, Image.open(io.BytesIO(data('Signal.png'))) as result:
                (self.folder/'check.json').write_text(json.dumps([result.size, result.getpixel((0,0))]))
                return result.size == im.size and not ImageChops.difference(ImageOps.invert(im),result.convert('RGB')).getbbox()
        if domain == 'vlc':
            return 'Codec Information' in self.windows() or 'Current Media Information' in self.windows()
        if domain == 'thunderbird':
            return 'Source' in self.windows() and 'Workshop invitation' in self.windows()
        raise ValueError(domain)

    def capture(self, domain, assets):
        skill, instruction, actions = CASES[domain]
        self.setup(domain, assets)
        rows, outcome = [], {}
        for i, action in enumerate([*actions, dict(type='terminate', reason='done')]):
            action = validate_action(action, 'desktop')
            obs = self.r.observe(self.sid)
            path = Path(unquote(urlsplit(obs['image_uri']).path))
            image = self.folder/f'{i:02d}.png'
            path.replace(image)
            with Image.open(image) as im:
                if im.size != (1920,1080):
                    raise ValueError('resolution')
                im.verify()
            if sha256(image.read_bytes()).hexdigest() != obs['screen_hash']:
                raise ValueError('frame hash')
            if not i and self.check(domain, assets, image):
                raise ValueError('goal already satisfied')
            terminal = action['type'] == 'terminate'
            state = self.windows()
            if terminal:
                ok = self.check(domain, assets, image)
                outcome = dict(success=ok, terminal_windows=state, precheck=False)
                reward = dict(total=float(ok),success=ok,reward_version='desktop-pilot-oracle-v1')
            else:
                result = self.r.execute(self.sid, action)
                if result['done'] or result['reward']['invalid_action']:
                    raise RuntimeError('invalid action')
                reward = result['reward']
            rows.append(dict(step=i, image=image.name, sha256=obs['screen_hash'], action=action, windows=state, reward=reward, done=terminal))
            (self.folder/'actions.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
            if not terminal:
                time.sleep(2.2 if action.get('keys') in (['f5'], ['ctrl','u'], ['ctrl','j']) or action.get('keys')==['ctrl','s'] else .95)
        return dict(domain=domain,skill=skill,instruction=instruction,steps=len(rows),sid=self.sid,**outcome)


def run_case(config, assets, out, domain, slot):
    sid='owtrain-'+uuid.uuid4().hex[:14]
    folder=out/domain
    folder.mkdir()
    with tempfile.TemporaryDirectory(dir=out) as state:
        volumes = set()
        r=OsworldRuntime(replace(config,state_dir=Path(state),capacity=1,port_base=9480+3*slot))
        try:
            r.create(sid,reference_timing=True)
            if sid not in r.restored or sid in r._desktops:
                raise RuntimeError('unexpected backend')
            name=r._container_name(sid)
            volumes=r._docker('inspect','-f','{{range .Mounts}}{{if eq .Type "volume"}} {{.Name}}{{end}}{{end}}',name).stdout.decode().split()
            info=Capture(r,sid,folder).capture(domain,assets)
        except Exception as exc:
            info=dict(domain=domain,sid=sid,success=False,error=f'{type(exc).__name__}: {str(exc)[:350]}')
        finally:
            if sid in r._sandboxes:
                r.destroy(sid)
            r._session.close()
        if r._docker('ps','-aq','--filter','name='+r._container_name(sid)+'$').stdout.strip():
            raise RuntimeError('desktop not removed')
        if set(volumes).intersection(r._docker('volume','ls','-q').stdout.decode().split()):
            raise RuntimeError('volume not removed')
        info['cleaned']=True
        (folder/'result.json').write_text(json.dumps(info,indent=2))
        print(domain,info['success'],info.get('steps'),info.get('error',''),flush=True)
        return info['success']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--tasks',nargs='+',choices=CASES,default=list(CASES))
    parser.add_argument('--jobs',type=int,choices=range(1,7),default=4)
    args=parser.parse_args()
    os.umask(0o077)
    s=Settings(_env_file=('.env','var/osworld.env'))
    os.environ['ALVAREZ_OSWORLD_TASKS_DIR']=str(s.osworld_tasks_dir)
    from alvarezgui.node_agent import osworld_tasks as ow
    from bench_osworld import preflight
    assert s.runtime_backend=='osworld' and len(set(args.tasks))==len(args.tasks)
    preflight(9480,len(args.tasks),s.osworld_memory)
    ow.upstream_module('desktop_env.controllers.python')
    ow.upstream_module('desktop_env.controllers.setup')
    config=runtime_from_settings(s).config
    args.out.mkdir(parents=True,exist_ok=False)
    assets=args.out.parent/'fixtures'
    if not assets.exists():fixtures(assets)
    if not (assets/'Dispatch.html').exists():board_fixture(assets)
    with ThreadPoolExecutor(args.jobs) as pool:
        results=list(pool.map(lambda x:run_case(config,assets,args.out,x[1],x[0]),enumerate(args.tasks)))
    print('verified',sum(results),'of',len(results));raise SystemExit(0 if all(results) else 1)
