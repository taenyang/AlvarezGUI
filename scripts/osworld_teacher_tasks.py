"""Original OSWorld training fixtures; no evaluation examples or scripted GUI solutions."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import io
import json
import subprocess
import time

from PIL import Image, ImageDraw, ImageOps

ROOT = '/home/user/Desktop/'
SKILLS = {
    'os': ('mkdir', 'rename', 'duplicate', 'organize', 'trash-temporary'),
    'chrome': ('signup', 'filter', 'schedule', 'rank', 'cart', 'archive'),
    'libreoffice_writer': ('italic', 'underline', 'center', 'replacement', 'append'),
    'libreoffice_calc': ('sum', 'average', 'max', 'difference', 'percentage', 'rename-sheet'),
    'libreoffice_impress': ('slide', 'duplicate-slide', 'remove-slide', 'reorder', 'retitle'),
    'vs_code': ('replace', 'sort', 'append', 'case', 'remove-line'),
    'gimp': ('rotate', 'vertical', 'grayscale', 'scale', 'half-turn'),
    'vlc': ('pause', 'speed', 'mute'),
    'thunderbird': ('source', 'save-as', 'print-preview', 'find'),
    'multi_apps': ('text-code', 'code-text', 'writer-text', 'calc-text', 'web-code', 'mail-text'),
}
WORDS = ('Alder', 'Birch', 'Delta', 'Willow', 'Canyon', 'Orchid', 'Pearl', 'Clover')


@dataclass(frozen=True)
class Case:
    domain: str
    skill: str
    seed: int

    @property
    def name(self):
        return f'{self.domain}-{self.skill}'

    @property
    def tag(self):
        return WORDS[self.seed % len(WORDS)]

    @property
    def code(self):
        return f'{self.tag}-{718 + self.seed * 31}'

    @property
    def limit(self):
        return 24 if self.domain in ('multi_apps', 'gimp', 'libreoffice_impress') else 18

    @property
    def goal(self):
        k, w = self.skill, self.tag
        if self.domain == 'os':
            return {'mkdir': f'In Project, create an empty subfolder named {w} Photos. Leave existing files alone.',
                    'rename': f'Rename the folder Incoming in Project to {w} Review. Preserve its contents.',
                    'duplicate': f'In Project, copy {w}.txt into the Backup subfolder, keeping the original.',
                    'organize': f'Move {w}.txt from Project into the Filed subfolder. Do not move Notes.txt.',
                    'trash-temporary': f'Move only the obsolete file {w}.tmp in Project to the Trash. Do not empty the Trash.'}[k]
        if self.domain == 'chrome':
            return {'signup': f'On this local event form, register team {w} for the {self.shift} session and submit.',
                    'filter': f'In the local inventory, filter to {w} and show only items in stock. Apply the filter.',
                    'schedule': f'In the local room planner reserve Room {self.seed + 2} for {self.shift}. Confirm the reservation.',
                    'rank': f'In the local queue, move {w} to the top and save the new order.',
                    'cart': f'Set the quantity of {w} notebooks to {self.seed + 2} on the local supplies form, then update the cart.',
                    'archive': f'Move the {w} ticket to Archived on the local board. Do not move other tickets.'}[k]
        if self.domain == 'libreoffice_writer':
            change = {'italic': 'Italicize only the first paragraph', 'underline': 'Underline only the first paragraph',
                      'center': 'Center only the heading paragraph', 'replacement': f'Replace every instance of DRAFT with {w}',
                      'append': f'Add a new final paragraph containing exactly Reviewed by {w}'}[k]
            return f'{change} in {w} Report.docx. Keep the rest of the text intact and save the document.'
        if self.domain == 'libreoffice_calc':
            if k == 'rename-sheet':
                return f'Rename the Budget worksheet in {w}.xlsx to {w} Plan. Keep all cell contents and save it.'
            what = {'sum': 'sum of B2 through B4', 'average': 'average of B2 through B4', 'max': 'maximum of B2 through B4',
                    'difference': 'difference B2 minus B3', 'percentage': 'ratio of B3 to B2 (a decimal, not percent formatting)'}[k]
            return f'In {w}.xlsx, use a formula in B5 to calculate the {what}. Save the workbook without changing the input data.'
        if self.domain == 'libreoffice_impress':
            if k == 'slide':
                return f'Start the {w} presentation and leave slide {2 + self.seed % 2} displayed in full-screen slideshow mode.'
            change = {'duplicate-slide': 'Duplicate the first slide immediately after itself', 'remove-slide': 'Delete the second slide',
                      'reorder': 'Move the third slide to the first position', 'retitle': f'Change the first slide title to {w} Briefing'}[k]
            return f'{change} in {w}.pptx. Keep the other slides intact and save.'
        if self.domain == 'vs_code':
            change = {'replace': f'Replace all appearances of NORTH with {w}', 'sort': 'Sort the lines in descending alphabetical order',
                      'append': f'Append a final line containing exactly Team: {w}', 'case': 'Convert all text to uppercase',
                      'remove-line': f'Delete just the line containing {w}'}[k]
            return f'In VS Code, edit {w}.txt: {change}. Save the file.'
        if self.domain == 'gimp':
            change = {'rotate': 'Rotate the entire image 90 degrees clockwise', 'vertical': 'Flip the image top to bottom',
                      'grayscale': 'Convert the image to grayscale', 'scale': f'Scale the image proportionally to {320 + 16*self.seed} pixels wide',
                      'half-turn': 'Rotate the image 180 degrees'}[k]
            return f'{change} in GIMP and overwrite {w}.png. Keep the whole composition.'
        if self.domain == 'vlc':
            return {'pause': f'Pause the {w} calibration clip in VLC, leaving it open.',
                    'speed': f'Set the playback speed of the {w} clip to exactly 1.50x in VLC. Keep it playing.',
                    'mute': f'Mute the {w} clip in VLC without pausing it.'}[k]
        if self.domain == 'thunderbird':
            return {'source': f'In Thunderbird, open the message source of the {w} memo. Leave the source visible.',
                    'save-as': f'Save the opened {w} memo in Thunderbird as {w} Archive.eml on the Desktop, preserving the original.',
                    'print-preview': f'Open the print preview of the {w} memo in Thunderbird and leave it visible. Do not print.',
                    'find': f'Use Thunderbird Find in the open memo to locate the word {w}. Leave the match highlighted and the find bar open.'}[k]
        src = {'text-code': 'Text Editor', 'code-text': 'VS Code', 'writer-text': 'Writer', 'calc-text': 'Calc',
               'web-code': 'Chrome', 'mail-text': 'Thunderbird'}[k]
        dst = 'VS Code' if k.endswith('-code') else 'Text Editor'
        return f'Read the {w} dispatch reference in {src}. Put just that reference into the open Receipt.txt in {dst} and save it.'

    @property
    def shift(self):
        return ('Morning', 'Afternoon', 'Evening')[self.seed % 3]

    @property
    def titles(self):
        return [self.tag+' Update', 'Forecast', 'Milestones']

    @property
    def numbers(self):
        return [80 + 10*self.seed, 12 + self.seed, 23 + self.seed]

    @property
    def lines(self):
        if self.skill == 'replace':
            return [self.tag + ' NORTH', 'Log: NORTH', 'West']
        return ['River', self.tag, 'Summit', 'Brook']

    @property
    def paragraphs(self):
        return [self.tag + ' Overview', 'Status: DRAFT', 'Save the DRAFT for Monday.']

    def io_source(self):
        return {'text-code': 'text', 'code-text': 'vs_code', 'writer-text': 'libreoffice_writer',
                'calc-text': 'libreoffice_calc', 'web-code': 'chrome', 'mail-text': 'thunderbird'}[self.skill]

    def page(self):
        people = [self.tag, 'Indigo', 'Copper']
        shifts = ['Morning', 'Afternoon', 'Evening']
        def select(name, values):
            return f'<select id="{name}"><option value="">Choose...</option>' + ''.join(f'<option>{x}</option>' for x in values) + '</select>'
        def confirm(label, value):
            return f'<button onclick="done({value})">{label}</button>'
        people = [people[1], people[2], people[0]] if self.seed % 2 else [people[2], people[0], people[1]]
        rows = ''.join(f'<li><span>{name}</span> <button onclick="up(this)">Move up</button></li>' for name in people)
        if self.domain == 'multi_apps':
            html = f'<h2>Dispatch reference</h2><p>{self.code}</p>'
        elif self.skill == 'signup':
            html = 'Team <input id="team"> Session '+select('slot',shifts)+confirm('Register',"team.value+' '+slot.value")
        elif self.skill == 'filter':
            html = 'Brand '+select('brand', people)+'<label><input id="stock" type="checkbox"> In stock only</label>'+confirm('Apply',"brand.value+' '+stock.checked")
        elif self.skill == 'schedule':
            html = 'Room '+select('room',list(range(1,10)))+' Session '+select('slot',shifts)+confirm('Confirm',"room.value+' '+slot.value")
        elif self.skill == 'rank':
            html = f'<ol id="items">{rows}</ol>'+confirm('Save order',"Array.from(items.querySelectorAll('span')).map(n=>n.innerText).join('-')")
        elif self.skill == 'cart':
            html = f'{self.tag} notebooks <input id="qty" type="number" value="1" min="1">'+confirm('Update cart','qty.value')
        else:
            html = ''.join(f'<div>{name} <button onclick="done(\'{name}\')">Archive</button></div>' for name in people)
        return f'''<!doctype html><title>{self.tag} Studio</title><style>body{{font:25px sans-serif;background:#eef3f8;color:#163352}}
        main{{margin:110px auto;padding:42px;width:760px;background:white}} input,select,button{{font-size:24px;padding:12px;margin:15px}}button{{background:#165685;color:white;border:0;border-radius:8px}}</style>
        <main><h1>{self.tag} Studio</h1><section id="form">{html}</section></main><script>
        function done(v){{document.title='Complete: '+v;document.querySelector('section').textContent=document.title}}
        function up(b){{let e=b.parentNode;if(e.previousElementSibling)e.parentNode.insertBefore(e,e.previousElementSibling)}}
        </script>'''

    def setup(self, cap, folder):
        from docx import Document
        from openpyxl import Workbook
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        d, k, w = self.domain, self.skill, self.tag
        cap.r._disable_key_autorepeat(cap.sid)
        def put(name, content=None):
            if content is not None:
                (folder/name).write_text(content)
            cap.r._upload(cap.sid, ROOT+name, folder/name)
            return ROOT+name
        multi = d == 'multi_apps'
        if multi:
            dst = 'code' if k.endswith('-code') else 'gedit'
            cap.launch([dst, put('Receipt.txt','')], 'Receipt.txt', 4)
            d = self.io_source()
        if d == 'os':
            base = ROOT+'Project'
            cap.cmd('mkdir','-p',base+'/Backup',base+'/Filed',base+'/Incoming')
            put('Notes.txt','Agenda');cap.cmd('mv',ROOT+'Notes.txt',base+'/Notes.txt')
            name = w+('.tmp' if k=='trash-temporary' else '.txt')
            cap.cmd('mv',put(name,self.code),base+'/'+name)
            cap.cmd('mv',put('draft.txt','Workshop'),base+'/Incoming/draft.txt')
            cap.launch(['nautilus',base],'Project')
        elif d in ('vs_code','text'):
            cap.launch(['code' if d=='vs_code' else 'gedit',put(w+'.txt',self.code if multi else '\n'.join(self.lines)+'\n')],w+'.txt',4)
        elif d == 'chrome':
            cap.launch(['google-chrome','--no-first-run','--start-maximized','file://'+put(w+'.html',self.page())],w+' Studio')
        elif d == 'libreoffice_writer':
            doc=Document()
            for line in ([w+' dispatch reference', self.code] if multi else self.paragraphs):doc.add_paragraph(line)
            doc.save(folder/(w+' Report.docx'));cap.launch(['libreoffice',put(w+' Report.docx')],w+' Report.docx',4)
        elif d == 'libreoffice_calc':
            wb=Workbook();sheet=wb.active;sheet.title='Budget'
            sheet.column_dimensions['A'].width=25;sheet.column_dimensions['B'].width=23
            sheet.append(['Team','Reference'] if multi else ['Category','Units'])
            if multi:sheet.append([w,self.code])
            else:
                for name,n in zip(('Studio','Lab','Field'),self.numbers):sheet.append([name,n])
                sheet['A5']='Result'
            wb.save(folder/(w+'.xlsx'));cap.launch(['libreoffice',put(w+'.xlsx')],w+'.xlsx',4)
        elif d == 'libreoffice_impress':
            slides=Presentation()
            for title,color in zip(self.titles,['24435C','297450','783D64']):
                slide=slides.slides.add_slide(slides.slide_layouts[0]);slide.background.fill.solid()
                slide.background.fill.fore_color.rgb=RGBColor.from_string(color);slide.shapes.title.text=title
                slide.shapes.title.text_frame.paragraphs[0].runs[0].font.color.rgb=RGBColor.from_string('FFFFFF')
            slides.save(folder/(w+'.pptx'));cap.launch(['libreoffice',put(w+'.pptx')],w+'.pptx',4)
        elif d == 'gimp':
            im=Image.new('RGB',(800,500),(34,48,112+self.seed*8));draw=ImageDraw.Draw(im)
            draw.rectangle((55,40,280,200),fill='#ed5949');draw.ellipse((400,202,749,452),fill='#ffbc41')
            im.save(folder/(w+'.png'));cap.launch(['gimp',put(w+'.png')],w,4)
        elif d == 'thunderbird':
            msg=f'From: Lab <lab@example.invalid>\nTo: Desk <desk@example.invalid>\nSubject: {w} memo\nDate: Thu, 20 Aug 2026 10:20:00 +0000\nContent-Type: text/plain; charset=utf-8\n\n{w} dispatch reference: {self.code}\n'
            cap.launch(['thunderbird','-offline','-file',put(w+'.eml',msg)],w+' memo',4)
        elif d == 'vlc':
            import imageio_ffmpeg
            # A static, silent, generated test pattern; no external media.
            video=folder/(w+'.mp4')
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-f','lavfi','-i',
                            f'color=c=0x1c{50+self.seed}72:size=640x360:rate=5','-f','lavfi','-i','anullsrc=r=22050:cl=mono','-t','300','-c:a','aac','-c:v','libx264','-threads','1',str(video)],check=True)
            cap.launch(['vlc','--no-video-title-show',put(video.name)],video.name,8)
        else:raise ValueError(d)

    def measure(self,cap,folder,frame):
        """Return (actual, expected) for upstream exact_match. Not used for choosing actions."""
        d,k,w=self.domain,self.skill,self.tag
        def data(name):
            b=cap.r._guest_file(cap.sid,ROOT+name)
            if b is None:raise ValueError('missing task file')
            return b
        if d=='os':
            cmd='''import json,pathlib,hashlib
p=pathlib.Path.home()/'Desktop'/'Project'
print(json.dumps({str(f.relative_to(p)):('dir' if f.is_dir() else hashlib.sha256(f.read_bytes()).hexdigest()) for f in p.rglob('*')}))'''
            actual=json.loads(cap.cmd('python','-c',cmd));name=w+('.tmp' if k=='trash-temporary' else '.txt')
            h=lambda x:hashlib.sha256(x.encode()).hexdigest()
            exp={'Backup':'dir','Filed':'dir','Incoming':'dir','Incoming/draft.txt':h('Workshop'),'Notes.txt':h('Agenda'),name:h(self.code)}
            if k=='mkdir':exp[w+' Photos']='dir'
            if k=='rename':
                for suffix in ('','/draft.txt'):exp[w+' Review'+suffix]=exp.pop('Incoming'+suffix)
            if k=='duplicate':exp['Backup/'+name]=h(self.code)
            if k=='organize':exp['Filed/'+name]=exp.pop(name)
            if k=='trash-temporary':
                exp.pop(name);actual['trash']=cap.cmd('python','-c',f"import pathlib;print((pathlib.Path.home()/'.local/share/Trash/files/{name}').is_file())").strip();exp['trash']='True'
            return actual,exp
        if d=='multi_apps':
            src,=[f for f in folder.iterdir() if f.name!='Receipt.txt']
            return [data('Receipt.txt').decode().rstrip('\n'),data(src.name)==src.read_bytes()],[self.code,True]
        if d=='vs_code':
            lines=self.lines
            exp={'sort':sorted(lines,reverse=True),'case':[x.upper() for x in lines], 'remove-line':[x for x in lines if x!=w],
                 'append':lines+['Team: '+w], 'replace':[x.replace('NORTH',w) for x in lines]}[k]
            return data(w+'.txt').decode().splitlines(),exp
        if d=='chrome':
            expected={'signup':w+' '+self.shift,'filter':w+' true','schedule':str(self.seed+2)+' '+self.shift,
                      'rank':w+'-Indigo-Copper' if self.seed%2 else w+'-Copper-Indigo', 'cart':str(self.seed+2),'archive':w}[k]
            titles=[s.split(None,4)[-1] for s in cap.windows().splitlines() if 'google-chrome.Google-chrome' in s]
            return titles,['Complete: '+expected+' - Google Chrome']
        if d=='libreoffice_writer':
            from docx import Document
            doc=Document(io.BytesIO(data(w+' Report.docx')));paras=doc.paragraphs
            exp=self.paragraphs
            if k=='replacement':exp=[s.replace('DRAFT',w) for s in exp]
            if k=='append':exp.append('Reviewed by '+w)
            actual=[p.text for p in paras]
            if k=='center':return [actual,[p.alignment==1 for p in paras]],[exp,[True,False,False]]
            if k in ('italic','underline'):
                marks=[[bool(getattr(run,k)) for run in p.runs if run.text] for p in paras]
                return [actual,[set(x)=={i==0} for i,x in enumerate(marks)]],[exp,[True]*3]
            return actual,exp
        if d=='libreoffice_calc':
            from openpyxl import load_workbook
            blob=data(w+'.xlsx');wb=load_workbook(io.BytesIO(blob));sheet=wb.active;nums=self.numbers
            if k=='rename-sheet':return [wb.sheetnames,list(sheet.values)],[[w+' Plan'],list(load_workbook(folder/(w+'.xlsx')).active.values)]
            value=load_workbook(io.BytesIO(blob),data_only=True).active['B5'].value
            expected={'sum':sum(nums),'max':max(nums),'average':sum(nums)/3,'difference':nums[0]-nums[1],'percentage':nums[1]/nums[0]}[k]
            orig=load_workbook(folder/(w+'.xlsx')).active
            same=all(cell.value==sheet[cell.coordinate].value for line in orig for cell in line if cell.coordinate!='B5')
            return [same,sheet['B5'].data_type,round(value,6) if type(value) in (int,float) else None],[True,'f',round(expected,6)]
        if d=='libreoffice_impress':
            if k=='slide':
                color=[(41,116,80),(120,61,100)][self.seed%2]
                with Image.open(frame) as im:return sum(n for n,c in im.convert('RGB').getcolors(1<<24) if c==color)>im.width*im.height*.60,True
            from pptx import Presentation
            titles=self.titles;slides=Presentation(io.BytesIO(data(w+'.pptx'))).slides
            exp={'duplicate-slide':[titles[0],*titles],'remove-slide':[titles[0],titles[2]],
                 'reorder':[titles[2],*titles[:2]],'retitle':[w+' Briefing',*titles[1:]]}[k]
            return [sl.shapes.title.text if sl.shapes.title is not None else '' for sl in slides],exp
        if d=='gimp':
            import numpy as np
            with Image.open(io.BytesIO(data(w+'.png'))) as raw,Image.open(folder/(w+'.png')) as orig:
                if k=='grayscale':
                    a=np.array(raw.convert('RGB'),dtype=float);return [raw.size==orig.size,bool(np.max(a.max(2)-a.min(2))<2),bool(a.std()>12)],[True]*3
                target={'rotate':orig.transpose(Image.Transpose.ROTATE_270),'vertical':ImageOps.flip(orig),
                        'half-turn':orig.transpose(Image.Transpose.ROTATE_180),'scale':orig.resize((320+16*self.seed,200+10*self.seed))}[k]
                if raw.size!=target.size:return False,True
                diff=np.abs(np.asarray(raw.convert('RGB'),dtype=float)-np.asarray(target,dtype=float))
                return bool(diff.mean()<1 if k=='scale' else diff.max()==0),True
        if d=='vlc':
            field={'pause':'PlaybackStatus','speed':'Rate','mute':'Volume'}[k]
            code=f'''import dbus
bus=dbus.SessionBus();name=next(n for n in bus.list_names() if n.startswith('org.mpris.MediaPlayer2.vlc'))
obj=bus.get_object(name,'/org/mpris/MediaPlayer2');print(obj.Get('org.mpris.MediaPlayer2.Player','{field}',dbus_interface='org.freedesktop.DBus.Properties'))'''
            val=cap.cmd('python','-c',code).strip()
            if not val:raise RuntimeError('VLC status unavailable')
            if k=='speed':return [float(val),cap.cmd('python','-c',code.replace("'Rate'","'PlaybackStatus'")).strip()],[1.5,'Playing']
            if k=='mute':
                # VLC retains the pre-mute MPRIS volume. Verify the real audio stream's mute flag.
                streams=cap.cmd('env','LC_ALL=C','pactl','list','sink-inputs').split('Sink Input #')[1:]
                muted=[('Mute: yes' in x and 'Corked: no' in x) for x in streams if 'vlc' in x.lower()]
                if len(muted)!=1:raise RuntimeError('missing or ambiguous VLC stream')
                return [muted[0],cap.cmd('python','-c',code.replace("'Volume'","'PlaybackStatus'")).strip()],[True,'Playing']
            return val,'Paused'
        if d=='thunderbird':
            if k=='find':
                code="""import pyatspi as a
print(any(w.getState().contains(a.STATE_SHOWING) and w.getRoleName() in ('entry','text') and w.queryText().getText(0,-1)==%r for app in a.Registry.getDesktop(0) if 'thunderbird' in app.name.lower() for w in a.findAllDescendants(app,lambda x:x.getRoleName() in ('entry','text'))))"""%w
                return cap.cmd('python','-c',code).strip(),'True'
            titles=[s.split(None,4)[-1] for s in cap.windows().splitlines() if 'thunderbird' in s.lower()]
            if k=='save-as':
                from email import message_from_bytes
                def fields(blob):
                    msg=message_from_bytes(blob or b'')
                    return [msg[key] for key in ('From','To','Subject')]+[msg.get_payload(decode=True).strip()]
                saved=cap.r._guest_file(cap.sid, ROOT+w+' Archive.eml')
                orig=(folder/(w+'.eml')).read_bytes()
                return [fields(saved)==fields(orig),data(w+'.eml')==orig],[True,True]
            if k=='print-preview':
                code="""import pyatspi as a
print(any(obj.name=='Print Preview' and obj.getRoleName()=='internal frame' and obj.getState().contains(a.STATE_SHOWING) for app in a.Registry.getDesktop(0) if 'thunderbird' in app.name.lower() for obj in a.findAllDescendants(app,lambda x:x.getRoleName()=='internal frame')))"""
                return cap.cmd('python','-c',code).strip(),'True'
            token='Source of: file:///home/user/Desktop/'+w+'.eml'
            return any(token.lower() in title.lower() for title in titles),True
        raise ValueError(d)
