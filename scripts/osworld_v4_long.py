"""Separate V4 long-workflow wave. Run as a standalone process, never change a frozen office batch."""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path

if __package__:
    from . import collect_osworld_v4 as runner, osworld_teacher_v4 as office
else:
    import collect_osworld_v4 as runner
    import osworld_teacher_v4 as office

SKILLS = {'multi_apps': ('shift-roster', 'reconcile-prices', 'dispatch-register'),
          'chrome': ('supply-request', 'amend-reservations', 'reconcile-desks')}
RECOVERY = {'reconcile-prices', 'amend-reservations', 'reconcile-desks'}


@dataclass(frozen=True)
class Case(office.Case):
    def __post_init__(self):
        if self.skill not in SKILLS.get(self.domain, ()) or type(self.seed) is not int or not 0 <= self.seed < len(office.TEAMS):
            raise ValueError('unknown long workflow')

    @property
    def records(self):
        return [(f'R{402+self.seed*13+i}', f'B{7+(self.seed+i*5)%23}', f'K{831+self.seed*9+i*13}',
                 10+(self.seed+7*i)%29, 25+(self.seed*3+13*i)%31) for i in range(9)]

    @property
    def source_name(self):
        return 'Stock.xlsx' if self.skill == 'reconcile-prices' else 'Desk.html'

    @property
    def goal(self):
        w = self.tag
        if self.domain == 'chrome':
            job = {'supply-request':'Complete the three supply orders from their corresponding request slips.',
                   'amend-reservations':'Repair the three rejected reservations using their booking slips. Keep correct entries as they are.',
                   'reconcile-desks':'Reconcile the three desk assignments with the signed duty sheets. Fix all discrepancies and preserve correct entries.'}[self.skill]
            return f'In the local {w} batch, {job} Copy values exactly. Review the combined summary, submit once all records are correct and confirm that the batch was filed.'
        job = {
            'shift-roster':'Use the local Chrome route board. Make a shift roster in board order, skipping only the third and seventh entries. Each route needs a separate line as Bay: Route (seal omitted).',
            'dispatch-register':'Use the local Chrome route board. Make a register in reverse board order, omitting only the first and last rows of the original board. Each entry needs its own line as Route / Seal.',
            'reconcile-prices':'Check Stock.xlsx against the existing price list. Correct the stale unit prices, restore missing rows and remove the cancelled route not in the workbook. List all nine routes in sheet order as Route: Price, one per line, as whole numbers.',
        }[self.skill]
        return f'{job} Use the actual values in place of field names. Put Team: {w} as the first line and End of shift as the final line. Save the open {w}.txt in Text Editor and leave the source unchanged.'

    @property
    def lines(self):
        if self.skill == 'shift-roster':
            body = [f'{b}: {r}' for i,(r,b,*_) in enumerate(self.records) if i not in (2,6)]
        elif self.skill == 'dispatch-register':
            body = [f'{r} / {s}' for r,_,s,*_ in self.records[-2:0:-1]]
        else:
            body = [f'{r}: {price}' for r,_,_,_,price in self.records]
        return [f'Team: {self.tag}', *body, 'End of shift']

    def setup(self, cap, folder):
        if self.skill != 'reconcile-prices':
            return super().setup(cap,folder)
        cap.r._disable_key_autorepeat(cap.sid)
        name = self.tag+'.txt'
        old = [self.lines[0], 'R999: 81'] + [f'{r}: 99' for r,*_ in self.records[::2]] + [self.lines[-1]]
        (folder/name).write_text('\n'.join(old)+'\n')
        self.workbook().save(folder/self.source_name)
        for f,app in [(name,'gedit'),(self.source_name,'libreoffice')]:
            cap.r._upload(cap.sid,office.ROOT+f,folder/f)
            cap.launch([app,office.ROOT+f],f,4)

    def slips(self):
        for i,(r,b,s,n,price) in enumerate(self.records[::3]):
            if self.skill == 'supply-request':
                yield 'Request slip', {'Order':r,'Dock':b,'Crates':str(n)}, {}
            elif self.skill == 'amend-reservations':
                yield 'Booking slip', {'Group':self.tag,'Room':b,'Guests':str(n),'Voucher':s}, {
                    'Group':self.tag,'Room':'B00','Guests':'99','Voucher':'K000'}
            else:
                zone = ('West','East','South','North')[(self.seed+i)%4]
                yield 'Signed duty sheet', {'Zone':zone,'Desk':b,'Badge':s,'Shift':r}, {
                    'Zone':zone,'Desk':'B00','Badge':'K000','Shift':'R000'}

    def form(self):
        # Reuse the office grader: the window title must encode every submitted field, not a success flag.
        return self.tag, [], [v for _,slip,_ in self.slips() for v in slip.values()], set(), 'Submit'

    def page(self):
        if self.domain == 'multi_apps':
            return super().page()
        parts = []
        for i,(heading,slip,old) in enumerate(self.slips(),1):
            note = ''.join(f'<p>{k}: <strong>{escape(v)}</strong></p>' for k,v in slip.items())
            fields = ''.join(f'<p><label>{k} <input autocomplete="off" value="{old.get(k, "")}"></label></p>' for k in slip)
            parts.append(f'<section hidden><aside>{heading} {i}{note}</aside><h2>Record {i} of 3</h2>{fields}</section>')
        return f'''<!doctype html><title>Field desk</title><style>body{{margin:6% 12%;font:26px sans-serif;color:#173b50}}
        input,button{{font:25px sans-serif;padding:7px}}aside{{float:right;width:35%;padding:24px;background:#e3f4ff}}
        button{{margin-right:18px}}h2{{font-size:28px}}</style><h1>{self.tag} batch</h1>''' + ''.join(parts) + '''
        <section hidden><h2>Review all entries</h2><div></div></section><button id="prev">Back</button><button id="next">Next</button>
        <script>const pages=Array.from(document.querySelectorAll('section'));
        const nextButton=document.querySelector('#next'), prevButton=document.querySelector('#prev');let index=0;
        const values=page=>Array.from(page.querySelectorAll('input'),f=>f.value);
        function show(){pages.forEach((p,i)=>p.hidden=i!==index);prevButton.disabled=index===0;
        nextButton.textContent=['Next','Next','Review','Submit'][index];
        if(index===3) document.querySelector('div').innerText=pages.slice(0,3).map((p,i)=>'Record '+(i+1)+': '+values(p).join(' / ')).join('\\n');}
        prevButton.onclick=()=>{index--;show()};nextButton.onclick=()=>{if(index<3){index++;show();return}
        const result=pages.slice(0,3).flatMap(values).map(encodeURIComponent).join('/');
        document.title='Recorded: '+result;document.body.textContent='Batch filed: '+result;};show();</script>'''


def main():
    import sys
    # runner.main owns its process. Include both inherited fixture code and collector in the frozen source set.
    catalog = sys.modules[__name__]
    runner.tasks = catalog
    runner.WAVE = runner.batch.Batch('osworld-teacher-v4-long-02',catalog,tuple(range(10)),10,5)
    original = runner.batch.plan
    def bound_plan(config, wave):
        plan = original(config,wave)
        path = Path(office.__file__)
        plan['sources'][path.name] = runner.ot.sha(path.read_bytes())
        return plan
    runner.batch.plan = bound_plan
    runner.main()


if __name__ == '__main__':
    main()
