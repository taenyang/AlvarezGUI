"""V4 wave 1: original offline office workflows. No official task data or scripted answers."""
from __future__ import annotations

import io
from dataclasses import dataclass

if __package__:
    from .osworld_teacher_tasks import Case as BaseCase, ROOT
else:
    from osworld_teacher_tasks import Case as BaseCase, ROOT

SKILLS = {
    'multi_apps': ('route-brief', 'stock-audit', 'repair-handoff', 'price-check'),
    'libreoffice_calc': ('repair-ledger', 'weekly-stats', 'sort-orders', 'two-periods'),
    'libreoffice_impress': ('agenda-refresh', 'repair-deck', 'insert-copy', 'trim-briefing'),
    'chrome': ('recover-booking', 'repair-labels'),
}
RECOVERY = {'repair-handoff', 'repair-ledger', 'repair-deck', 'recover-booking', 'repair-labels'}
TEAMS = ('Hazel', 'Saffron', 'Jade', 'Terra', 'Copper', 'Topaz', 'Flint', 'Lilac', 'Indigo', 'Onyx', 'Coral')


def cells(blob):
    from openpyxl import load_workbook
    book = load_workbook(io.BytesIO(blob))
    result = {}
    for sheet in book:
        values = {}
        for line in sheet:
            for cell in line:
                if cell.value is not None:
                    value = cell.value
                    if cell.data_type == 'f':
                        value = value.upper().replace('$', '').replace(' ', '')
                    values[cell.coordinate] = [cell.data_type, value]
        result[sheet.title] = values
    return result


def deck_text(blob):
    from pptx import Presentation
    slides = Presentation(io.BytesIO(blob)).slides
    return [[s.text for s in slide.shapes if s.has_text_frame and s.text] for slide in slides]


@dataclass(frozen=True)
class Case(BaseCase):
    def __post_init__(self):
        if self.skill not in SKILLS.get(self.domain, ()) or type(self.seed) is not int or not 0 <= self.seed < len(TEAMS):
            raise ValueError('unknown V4 task')

    @property
    def tag(self):
        return TEAMS[self.seed]

    @property
    def limit(self):
        return 50

    @property
    def route(self):
        return f'R{235 + self.seed*17}'

    @property
    def index(self):
        # Both neighbours must exist for the route and price handoff tasks.
        return 1 + (self.seed * 2) % 3

    @property
    def records(self):
        return [(f'R{235 + self.seed*17 + i-self.index}', f'B{4+(i*7+self.seed)%19}',
                 f'X{612+self.seed*9+i*13}', 12+(self.seed+3*i)%17, 35+(self.seed*7+11*i)%23)
                for i in range(5)]

    @property
    def goal(self):
        w, r, k = self.tag, self.route, self.skill
        if self.domain == 'multi_apps':
            work = {
                'route-brief': f'Consult the local Chrome route board for {r} and the row immediately below it. In the open Text Editor write one line per route in board order, each as Route / Bay / Seal, then a final line Signed: {w}.',
                'stock-audit': f'In the open Stock.xlsx find the smallest and largest Units. In the open Text Editor write three lines: first Low: followed by a space and the low route ID, then High: and the high route ID in the same format, then Audit: {w}.',
                'repair-handoff': f'The open handoff has a stale bay and seal and is still marked HOLD. Cross-check {r} on the local Chrome board. Fix those two values and change HOLD to READY. Preserve the rest of the text.',
                'price-check': f'Use Stock.xlsx to find the Unit price for {r} and for the route immediately above it. In the open Text Editor enter a first line Pricing: {w}, then one line per route as Route = Price, requested route first. Use whole numbers without currency symbols.',
            }[k]
            return work + f' Save {w}.txt without changing the source.'
        if self.domain == 'libreoffice_calc':
            work = {
                'repair-ledger': 'Correct all broken or missing formulas in D2:D6 to compute Units times Price for each row. Fix D7 to sum D2:D6 using SUM. Keep the already correct line totals.',
                'weekly-stats': 'In B8:B11 calculate the sum, average, minimum and maximum of B2:B6, respectively. Use SUM, AVERAGE, MIN and MAX formulas on that range. Rename the Orders sheet to '+w+' Weekly.',
                'sort-orders': 'Sort A2:C6 by Units from highest to lowest, keeping each row together. Keep the header on top. Rename the sheet to '+w+' Ranked.',
                'two-periods': 'Fill D2:D6 with formulas for Current minus Prior on each row. In D7 and D8 use SUM and AVERAGE respectively on D2:D6. Change the header in D1 to Net change.',
            }[k]
            return f'In {w}.xlsx, '+work+' Leave all other cell contents unchanged and save.'
        if self.domain == 'libreoffice_impress':
            work = {
                'agenda-refresh': f'Change the opening title to {w} launch, change the third slide title to {r} delivery and move that slide to second place.',
                'repair-deck': f'The briefing has two identical Draft slides. Remove one duplicate, rename the remaining Draft to {w} readiness and move it directly before Closing.',
                'insert-copy': f'Duplicate the second slide directly after itself. Change only the copy title to {w} follow-up. Move Closing to the very end.',
                'trim-briefing': f'Remove the two slides titled Internal and Parking. Change the final slide title to {w} review and move the Schedule slide before Costs.',
            }[k]
            return f'In the open {w}.pptx, '+work+' Preserve the other slide text and save.'
        if k == 'recover-booking':
            return f'The local booking for {r} was rejected. Use the visible dispatch note to correct the bay, driver and crate count. Keep the reference and shipment type unchanged. Submit and check the confirmation.'
        return f'The local label batch for {w} failed validation. Use the printed packing slips to repair the three flagged destinations. Preserve the unflagged labels. Save and confirm the batch.'

    @property
    def lines(self):
        r, bay, seal, _, price = self.records[self.index]
        if self.skill == 'repair-handoff':
            return [f'Route: {r}', f'Bay: {bay}', f'Seal: {seal}', 'Status: READY', f'Desk: {self.tag}']
        if self.skill == 'route-brief':
            return [' / '.join(row[:3]) for row in self.records[self.index:self.index+2]] + ['Signed: '+self.tag]
        if self.skill == 'stock-audit':
            ordered = sorted(self.records, key=lambda x:x[3])
            return ['Low: '+ordered[0][0], 'High: '+ordered[-1][0], 'Audit: '+self.tag]
        above = self.records[self.index-1]
        return ['Pricing: '+self.tag, f'{r} = {price}', f'{above[0]} = {above[4]}']

    @property
    def titles(self):
        first = self.tag+' planning'
        return {
            'agenda-refresh': [first, 'Risks', 'Schedule', 'Support', 'Closing'],
            'repair-deck': [first, 'Draft', 'Draft', 'Resources', 'Priorities', 'Closing'],
            'insert-copy': [first, 'Schedule', 'Closing', 'Questions'],
            'trim-briefing': [first, 'Internal', 'Costs', 'Parking', 'Schedule', 'Closing'],
        }[self.skill]

    @property
    def final_titles(self):
        w = self.tag
        return {
            'agenda-refresh': [w+' launch', self.route+' delivery', 'Risks', 'Support', 'Closing'],
            'repair-deck': [w+' planning', 'Resources', 'Priorities', w+' readiness', 'Closing'],
            'insert-copy': [w+' planning', 'Schedule', w+' follow-up', 'Questions', 'Closing'],
            'trim-briefing': [w+' planning', 'Schedule', 'Costs', w+' review'],
        }[self.skill]

    def workbook(self, final=False):
        from openpyxl import Workbook
        wb = Workbook()
        sheet = wb.active
        sheet.title = 'Orders'
        for col in 'ABCD':
            sheet.column_dimensions[col].width = 19
        k = self.skill
        headers = ['Route', 'Units', 'Unit price']
        if k == 'repair-ledger':
            headers.append('Line total')
        elif k == 'two-periods':
            headers = ['Route', 'Prior', 'Current', 'Net change' if final else 'Pending']
        sheet.append(headers)
        records = self.records
        if k == 'sort-orders' and final:
            records.sort(key=lambda x:-x[3])
            sheet.title = self.tag+' Ranked'
        for i, (r, _, _, units, price) in enumerate(records, 2):
            sheet.append([r, units, price])
            if k == 'repair-ledger':
                sheet[f'D{i}'] = f'=B{i}*C{i}' if final or i in (2,5) else (None if i == 4 else f'=B{i}+C{i}')
            if k == 'two-periods' and final:
                sheet[f'D{i}'] = f'=C{i}-B{i}'
        if k == 'weekly-stats':
            if final:
                sheet.title = self.tag+' Weekly'
            for i, name in enumerate(('SUM','AVERAGE','MIN','MAX'), 8):
                sheet[f'A{i}'] = name
                if final:
                    sheet[f'B{i}'] = f'={name}(B2:B6)'
        if k in ('two-periods','repair-ledger'):
            sheet['A7'] = 'Total'
            if final:
                sheet['D7'] = '=SUM(D2:D6)'
            elif k == 'repair-ledger':
                sheet['D7'] = '=SUM(D2:D5)'
            if k == 'two-periods':
                sheet['A8'] = 'Average'
                if final:
                    sheet['D8'] = '=AVERAGE(D2:D6)'
        return wb

    def form(self):
        r, bay, _, count, _ = self.records[self.index]
        if self.skill == 'recover-booking':
            return (f'Booking {r}', ['Reference','Bay','Driver','Crates','Type'],
                    [r, bay, self.tag, str(count), 'Ground'], {1,2,3}, 'Submit')
        return (f'Labels for {self.tag}', [x[0] for x in self.records], [x[1] for x in self.records],
                {self.index, (self.index+2)%5, (self.index+3)%5}, 'Save')

    def page(self):
        if self.domain == 'multi_apps':
            return '<!doctype html><title>Route board</title><h1>Route board</h1><pre style="font-size:30px">Route    Bay    Seal\n' + '\n'.join(
                f'{r:9}{b:7}{s}' for r,b,s,_,_ in self.records)+'</pre>'
        title, labels, values, flagged, button = self.form()
        fields = ''.join(f'<div><label>{label} <input value="{("OLD" if i in flagged else value)}"></label>'
                         + (' <b>Check value</b>' if i in flagged else '')+'</div>'
                         for i,(label,value) in enumerate(zip(labels,values)))
        note = ''.join(f'<p>{label}: {value}</p>' for label,value in zip(labels,values))
        return f'''<!doctype html><title>Field desk</title><style>body{{margin:40px;font:24px sans-serif}}
        input,button{{font:24px sans-serif;padding:6px}}div{{margin:22px}}b{{color:#ae331e}}aside{{float:right;margin-right:22%}}</style>
        <h1>{title}</h1><aside><strong>Dispatch note / Packing slips</strong>{note}</aside>
        <p>Validation failed. Check the flagged entries.</p>{fields}<button>{button}</button>
        <script>document.querySelector('button').onclick=()=>{{
        const result=Array.from(document.querySelectorAll('input'),x=>encodeURIComponent(x.value)).join('/');
        document.title='Recorded: '+result;document.body.textContent='Recorded: '+result;}};</script>'''

    @property
    def source_name(self):
        return 'Stock.xlsx' if self.skill in ('stock-audit','price-check') else 'Desk.html'

    def setup(self, cap, folder):
        cap.r._disable_key_autorepeat(cap.sid)
        def put(name):
            cap.r._upload(cap.sid, ROOT+name, folder/name)
            return ROOT+name
        if self.domain == 'multi_apps':
            name = self.tag+'.txt'
            text = ''
            if self.skill == 'repair-handoff':
                text = f'Route: {self.route}\nBay: B99\nSeal: X000\nStatus: HOLD\nDesk: {self.tag}\n'
            (folder/name).write_text(text)
            cap.launch(['gedit',put(name)], name, 3)
        if self.domain == 'libreoffice_impress':
            from pptx import Presentation
            deck = Presentation()
            for title in self.titles:
                slide = deck.slides.add_slide(deck.slide_layouts[5])
                slide.shapes.title.text = title
            name = self.tag+'.pptx'
            deck.save(folder/name)
            cap.launch(['libreoffice',put(name)], name, 4)
        elif self.domain == 'libreoffice_calc' or self.source_name == 'Stock.xlsx':
            name = self.tag+'.xlsx' if self.domain == 'libreoffice_calc' else self.source_name
            self.workbook().save(folder/name)
            cap.launch(['libreoffice',put(name)], name, 4)
        else:
            (folder/self.source_name).write_text(self.page())
            cap.launch(['google-chrome','--no-first-run','--start-maximized','file://'+put(self.source_name)],
                       'Field desk' if self.domain == 'chrome' else 'Route board', 3)

    def measure(self, cap, folder, frame):
        def data(name):
            blob = cap.r._guest_file(cap.sid, ROOT+name)
            if blob is None:
                raise ValueError('missing exercise file')
            return blob
        if self.domain == 'libreoffice_calc':
            buf = io.BytesIO()
            self.workbook(final=True).save(buf)
            actual = cells(data(self.tag+'.xlsx'))
            if self.skill == 'repair-ledger':
                for i in range(2,7):
                    sheet = actual.get('Orders', {})
                    if sheet.get(f'D{i}') == ['f', f'=C{i}*B{i}']:
                        sheet[f'D{i}'] = ['f', f'=B{i}*C{i}']
            return actual, cells(buf.getvalue())
        if self.domain == 'libreoffice_impress':
            return deck_text(data(self.tag+'.pptx')), [[title] for title in self.final_titles]
        same = data(self.source_name) == (folder/self.source_name).read_bytes()
        if self.domain == 'multi_apps':
            return [data(self.tag+'.txt').decode().splitlines(), same], [self.lines, True]
        titles = [line.split(None,4)[-1] for line in cap.windows().splitlines() if 'google-chrome.Google-chrome' in line]
        return [titles, same], [['Recorded: '+'/'.join(self.form()[2])+' - Google Chrome'], True]
