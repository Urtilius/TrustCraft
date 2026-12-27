"""Desktop entry point for TrustCraft v0.8.5. Place next to chat.py."""
import contextlib
import functools
import io
import json
import os
from pathlib import Path
import queue
import re
import sys
import threading
import subprocess

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True


def alert(text):
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, 'TrustCraft', 0x10)
    else:
        print(text, file=sys.stderr)


# Windows .pyw associations normally use the system interpreter. Prefer
# the existing local environment to keep optional dependencies like DDGS.
if __name__ == '__main__' and sys.platform == 'win32':
    local = ROOT / '.venv' / 'Scripts' / 'pythonw.exe'
    if (local.is_file() and Path(sys.executable) != local
            and os.environ.get('TRUSTCRAFT_WINDOW_CHILD') != '1'):
        try:
            subprocess.Popen([str(local), '-B', str(Path(__file__).resolve())], cwd=ROOT,
                             env=dict(os.environ, TRUSTCRAFT_WINDOW_CHILD='1'))
        except OSError:
            pass  # The application core also runs with standard Python.
        else:
            raise SystemExit(0)

try:
    import tkinter as tk
    from tkinter import messagebox, ttk
    if not (ROOT / 'chat.py').is_file():
        raise FileNotFoundError('Положите TrustCraft.pyw рядом с chat.py в папке TrustCraft.')
    import chat
    from app import dialog, record_commands, web_search
except Exception as exc:
    alert(f'Не удалось открыть TrustCraft.\n{exc}\nНужны TrustCraft v0.8.5 и Python с Tkinter.')
    raise SystemExit(1)


class Session:
    """One worker runs the original CLI loop; only its I/O is adapted."""
    def __init__(self, path):
        self.path = path
        self.commands = queue.Queue()
        self.decisions = queue.Queue()
        self.events = queue.Queue()
        self.output = io.StringIO()
        self.first = True
        self.pending = None

    def start(self):
        threading.Thread(target=self.run, name='TrustCraft', daemon=True).start()

    def flush(self):
        value = self.output.getvalue().strip()
        self.output.seek(0)
        self.output.truncate()
        return value

    def preview(self, key, scope, value, report, output=None):
        self.pending = (key, scope, value, report)
        dialog.preview(key, scope, value, report, output)

    def read(self, prompt):
        match = re.fullmatch(r'\n\[(.+?)( · приватно)?\] Вы> ', prompt)
        if match:
            name, private = match.groups()
            scope = next(k for k, v in dialog.SCOPES.items() if v == name)
            text = self.flush()
            self.pending = None
            settings = self.gate.settings(scope)
            rows = [] if private else self.records.candidates(scope)
            self.events.put(('ready', scope, bool(private), settings, rows, '' if self.first else text))
            self.first = False
            return self.commands.get()

        # Only a click in a dedicated dialog can approve an operation.
        proposal, self.pending = self.pending, None
        if prompt.startswith('Для отправки введите ПОИСК'):
            kind, token = 'search', 'ПОИСК'
        elif prompt.startswith('Для удаления этой сессии'):
            kind, token = 'delete', 'УДАЛИТЬ'
        elif proposal and prompt.startswith(('Сохранить?', 'Для применения изменения')):
            kind, token = 'memory', 'ДА'
        elif prompt.startswith('U —'):
            kind, token = 'lookup', 'ДА'
        elif prompt.startswith(('Переход очистит', 'Привязать её')):
            kind, token = 'change', 'ДА'
        else:
            raise RuntimeError('Неизвестный запрос подтверждения. Действие остановлено.')
        text = self.flush()
        self.events.put(('confirm', kind, prompt, proposal, text))
        return token if self.decisions.get() is True else ''

    def run(self):
        try:
            self.gate = chat.MemoryGate(self.path)
            self.records = chat.RecordGate(self.gate)
            chat.DB = self.path
            chat.input = self.read
            chat.preview = record_commands.preview = self.preview
            chat.run_record_command = functools.partial(record_commands.run_record_command, input_fn=self.read)
            chat.run_search = functools.partial(web_search.run_search, confirm=self.read)
            with contextlib.redirect_stdout(self.output):
                chat.main()
        except Exception as exc:
            self.events.put(('failure', f'{type(exc).__name__} · {exc}'))
        finally:
            chat.preview = record_commands.preview = dialog.preview
            chat.run_record_command = record_commands.run_record_command
            chat.run_search = web_search.run_search
            chat.__dict__.pop('input', None)
            self.events.put(('end',))


NAV = '#142C32'
SELECT = '#24474B'
MINT = '#89E6C1'
ACCENT = '#096A59'
DARK = '#152F35'
MUTED = '#536B71'
LINE = '#DDE7E5'
BG = '#F5F8F7'
WHITE = '#FFFFFF'
PALE = '#E1F4ED'
FAMILY = 'Segoe UI' if sys.platform == 'win32' else 'DejaVu Sans'
SCALE = 1.0


def px(n):
    return round(n * SCALE)


def font(size=14, bold=False):
    return (FAMILY, -px(size), 'bold' if bold else 'normal')


def box(parent, bg=None, **kw):
    return tk.Frame(parent, bg=bg or parent['bg'], **kw)


def label(parent, text, size=14, color=DARK, bold=False, **kw):
    return tk.Label(parent, text=text, font=font(size, bold), fg=color, bg=parent['bg'],
                    bd=0, padx=0, pady=0, anchor='w', justify='left', **kw)


def button(parent, text, action, bg=ACCENT, fg=WHITE, hover='#085848', size=14, **kw):
    return tk.Button(parent, text=text, command=action, bg=bg, fg=fg,
                     activebackground=hover, activeforeground=fg, font=font(size, True),
                     cursor='hand2', relief='flat', bd=0, highlightthickness=0,
                     padx=px(12), pady=px(9), **kw)


def mark(parent, size):
    c = tk.Canvas(parent, width=px(size), height=px(size), bg=parent['bg'],
                  bd=0, highlightthickness=0)
    # Three offset rhombi representing layers of memory.
    for y, color in [(55, '#14796C'), (34, '#34B591'), (13, MINT)]:
        pts = [50, y-9, 97, y+12, 97, y+20, 50, y+42, 3, y+20, 3, y+12]
        c.create_polygon(*(px(x*size/100) for x in pts), fill=color)
    return c


def styled_text(parent, color=WHITE):
    wrap = box(parent, color)
    text = tk.Text(wrap, font=font(15), bg=color, fg=DARK, height=1, width=1, bd=0,
                   relief='flat', wrap='word', highlightthickness=0, spacing2=px(4),
                   selectbackground='#B7E9D7', selectforeground=DARK, state='disabled',
                   padx=px(19), pady=px(12), undo=False, exportselection=False)
    bar = ttk.Scrollbar(wrap, command=text.yview)
    def scroll(a, b):
        bar.set(a, b)
        if float(a) <= 0 and float(b) >= 1:
            bar.pack_forget()
        elif not bar.winfo_manager():
            bar.pack(side='right', fill='y', before=text)
    text.configure(yscrollcommand=scroll)
    text.pack(side='left', fill='both', expand=True)
    for tag, size, fg, strong, top, bottom in [
        ('label', 12, MUTED, True, 14, 5), ('name', 14, ACCENT, True, 13, 5),
        ('body', 15, DARK, False, 0, 7), ('key', 14, DARK, True, 7, 2),
        ('meta', 13, MUTED, False, 0, 5), ('good', 14, ACCENT, True, 4, 5),
        ('info', 14, MUTED, False, 4, 8), ('warning', 14, '#A24827', True, 6, 6)]:
        text.tag_configure(tag, font=font(size, strong), foreground=fg,
                           spacing1=px(top), spacing3=px(bottom))
    text.tag_configure('user', font=font(15), background=PALE, foreground=DARK,
                       lmargin1=px(11), lmargin2=px(11), rmargin=px(11),
                       spacing1=px(9), spacing3=px(9))
    return wrap, text


def write(widget, text, tag='body', extra=()):
    widget.configure(state='normal')
    widget.insert('end', str(text)+'\n', (tag, *extra))
    widget.configure(state='disabled')


def clear(widget):
    widget.configure(state='normal')
    widget.delete('1.0', 'end')
    widget.configure(state='disabled')


def format_versions(text):
    try:
        rows = json.loads(text)
        if not rows:
            return 'Версий в этой области пока нет.'
        result = []
        for r in reversed(rows):
            title = 'Текущая' if r['active'] else 'Предыдущая'
            result.append(f"{title} версия {r['version']}  ·  {dialog.SCOPES[r['scope']]}\n"
                          + dialog.describe(r))
        return '\n\n'.join(result)
    except (ValueError, KeyError, TypeError):
        return text


def decision_details(kind, prompt, proposal, text):
    if kind == 'memory':
        key, scope, value, report = proposal
        title = 'Сохранить в памяти?'
        details = [('label', dialog.SCOPES[scope].upper()), ('key', key),
                   ('good', dialog.describe(value))]
        changes = report['changes']
        if changes:
            details += [('label', 'ЧТО ИЗМЕНИТСЯ')]
            for change in changes:
                place = dialog.SCOPES[change['context']]
                before = dialog.describe(change['before'])
                after = dialog.describe(change['after'])
                details.append(('body', f'{place}   ·   {before}  →  {after}'))
            if scope == 'general':
                same = [v for k, v in dialog.SCOPES.items()
                        if k not in {c['context'] for c in changes}]
                if same:
                    details.append(('good', 'Без изменений · ' + ', '.join(same)))
        elif report['classification'] == 'duplicate':
            details.append(('info', 'Запись уже существует. Новая версия не потребуется.'))
        else:
            details.append(('info', 'Отдельное правило перестанет наследовать общее значение.'))
        if isinstance(value, dict) and value.get('archived'):
            details.append(('warning', 'Запись скроется из подбора. История останется в базе.'))
        return title, 'Сохранить', details

    title, action = {
        'lookup': ('Разрешить подбор?', 'На один запрос'),
        'search': ('Отправить запрос в интернет?', 'Отправить'),
        'delete': ('Удалить беседу?', 'Удалить'),
        'change': ('Сменить область?', 'Продолжить'),
    }[kind]
    if kind == 'search':
        body = text
    elif kind == 'lookup':
        body = 'Неясно, нужны ли для ответа личные сведения. Разрешить поиск по фактам и планам только для этого вопроса?'
    elif kind == 'delete':
        body = 'Удаление этой беседы и её сообщений из SQLite нельзя отменить.'
    else:
        body = text + '\n' + prompt.split('Введите')[0].strip()
    return title, action, [('body', body)]


class Window:
    def __init__(self, root, path):
        global SCALE
        self.root, self.path = root, path
        self.demo = path.name == 'demo.db'
        self.next_path = None
        self.session = Session(path)
        self.scope, self.private, self.busy = 'general', False, True
        self.last = ''
        self.started = False
        self.confirming = False
        self.switching = False
        self.stopped = False
        self.modal = None
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        SCALE = max(.73, min(root.winfo_fpixels('1i')/96, sw/1040, (sh-85)/625, 2.0))
        w, h = min(px(1210), sw-24), min(px(785), sh-85)
        root.geometry(f'{w}x{h}+{max(0,(sw-w)//2)}+{max(0,(sh-h-45)//2)}')
        root.minsize(min(w,px(960)), min(h,px(575)))
        root.configure(bg=LINE)
        root.title('TrustCraft   ·   ' + ('Демонстрация' if self.demo else 'Личная база') + '   /   0.8.5')
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.grid_rowconfigure(0, weight=1)
        root.grid_columnconfigure(1, weight=1)
        self.sidebar = box(root, NAV, width=px(209))
        self.sidebar.grid(row=0, column=0, sticky='nsew')
        self.sidebar.pack_propagate(False)
        self.center = box(root, BG)
        self.center.grid(row=0, column=1, sticky='nsew')
        self.rail = box(root, WHITE, width=px(277))
        self.rail.grid(row=0, column=2, sticky='nsew', padx=(1,0))
        self.rail.pack_propagate(False)
        self.make_nav()
        self.make_center()
        self.make_memory()
        root.after(40, self.poll)
        self.session.start()

    def make_nav(self):
        nav = self.sidebar
        brand = box(nav)
        brand.pack(fill='x', padx=px(18), pady=(px(23),px(26)))
        mark(brand, 33).pack(side='left')
        label(brand, 'TrustCraft', 21, WHITE, True).pack(side='left', padx=px(9))
        button(nav, '+   Новый чат', lambda: self.send('/new'), MINT, NAV,
               '#74D1AC').pack(fill='x', padx=px(14))
        self.navs = {}
        def item(key, caption, line):
            b = button(nav, caption, lambda: self.send(line), NAV, '#CADEDF', SELECT,
                       anchor='w')
            b.pack(fill='x', padx=px(13), pady=px(2))
            self.navs[key] = b
        def heading(name):
            label(nav,name,11,'#93B4B5',True).pack(anchor='w',padx=px(24),pady=(px(23),px(6)))
        heading('ОБЛАСТИ')
        for key in ('general', 'personal', 'work'):
            item(key, dialog.SCOPES[key], '/scope '+key)
        heading('ДИАЛОГ')
        item('why', 'Почему так?', '/why')
        item('help', 'Все команды', '/help all')
        foot = box(nav)
        foot.pack(side='bottom', fill='x', padx=px(14), pady=px(14))
        self.privacy = button(foot, 'Приватный чат', self.toggle_private, SELECT, WHITE, '#30595B')
        self.privacy.pack(fill='x', pady=(0,px(14)))
        box(foot, SELECT, height=1).pack(fill='x')
        label(foot, self.path.name, 13, MINT, True).pack(anchor='w',padx=px(9),pady=(px(12),0))
        button(foot, 'Сменить базу', self.switch, NAV, '#BED6D6', SELECT, 12,
               anchor='w').pack(fill='x')

    def make_center(self):
        area = self.center
        top = box(area, WHITE, height=px(68))
        top.pack(fill='x')
        top.pack_propagate(False)
        self.title = label(top, 'Общий', 18, DARK, True)
        self.title.pack(side='left',padx=(px(21),px(10)))
        stamp = box(top, PALE if self.demo else '#FEEACB')
        stamp.pack(side='right', padx=px(18))
        label(stamp,'ДЕМО' if self.demo else 'ЛИЧНАЯ БАЗА',11,
              ACCENT if self.demo else '#82461B',True).pack(padx=px(9),pady=px(5))
        box(area,LINE,height=1).pack(fill='x')
        footer = box(area)
        footer.pack(side='bottom',fill='x',padx=px(19),pady=(px(5),px(12)))
        self.status = label(footer, 'Открываем базу…',12,MUTED)
        self.status.pack(side='bottom',anchor='w',pady=(px(7),0))
        compose = box(footer,WHITE,highlightbackground='#BED4CE',highlightthickness=1)
        compose.pack(fill='x')
        self.go=button(compose,'↑',self.submit,size=18,width=2)
        self.go.pack(side='right',padx=px(11),pady=px(10))
        self.entry=tk.Text(compose,font=font(15),wrap='word',bg=WHITE,fg=DARK,bd=0,
                           width=1,height=2,highlightthickness=0,insertbackground=ACCENT,
                           undo=False,exportselection=False)
        self.entry.pack(side='left',fill='both',expand=True,padx=(px(13),0),pady=px(13))
        self.hint=label(compose,'Напишите сообщение…',15,MUTED)
        self.hint.configure(cursor='xterm')
        self.hint.bind('<Button-1>', lambda e: self.entry.focus_set())
        self.entry.bind('<<Modified>>',self.hint_state)
        self.hint_state()
        self.entry.bind('<Return>',self.enter)
        self.entry.bind('<KP_Enter>',self.enter)
        self.entry.bind('<Tab>',lambda e: (self.go.focus_set(), 'break')[1])
        self.entry.bind('<Control-a>',self.select_all)
        self.entry.bind('<Control-A>',self.select_all)
        self.go.configure(state='disabled')
        self.body=box(area)
        self.body.pack(fill='both',expand=True)
        self.log_box, self.log = styled_text(self.body,BG)
        self.home=box(self.body)

    def home_view(self,settings,rows):
        self.log_box.pack_forget()
        for child in self.home.winfo_children():
            child.destroy()
        self.home.pack(fill='both',expand=True)
        pane=box(self.home)
        pane.place(relx=.5,rely=.49,relwidth=.85,anchor='center')
        mark(pane,53).pack(pady=(0,px(11)))
        label(pane,'Приватный чат' if self.private else 'Что обсудим?',25,DARK,True).pack()
        subtitle='Переписка останется в оперативной памяти' if self.private else 'Выберите пример или задайте свой вопрос'
        label(pane,subtitle,13,MUTED).pack(pady=(px(6),px(20)))
        if self.private:
            choices=[('Как устроена память?', 'Как устроена память компьютера?'),
                     ('Доступ к фактам', '/memory'), ('Вернуться в обычный чат','/normal')]
        else:
            style='Отвечай подробно' if settings.get('response_length')!='detailed' else 'Отвечай кратко'
            plan=next((r['record_key'] for r in rows if r['kind']=='plan'),None)
            choices=[(style,style)]
            if plan:
                choices += [('Открыть план «'+plan+'»','/plan-show '+plan)]
            elif any(r['record_key']=='город' for r in rows):
                choices += [('Какой мой город?', 'Какой мой город?')]
            else:
                choices += [('Объясни, что такое алгоритм', 'Объясни, что такое алгоритм.')]
            choices += [('Что такое город?', 'Что такое город?') if not plan else
                        ('Какой язык я изучаю?', 'Какой язык программирования я изучаю?')]
        for title, line in choices:
            tile=box(pane,WHITE,highlightbackground=LINE,highlightthickness=1)
            tile.pack(fill='x',pady=px(4))
            button(tile, title[:38]+('…' if len(title)>38 else ''), lambda s=line:self.send(s),
                   WHITE,ACCENT,PALE,14,anchor='w',width=1).pack(fill='x',pady=px(3),padx=px(3))

    def make_memory(self):
        rail = self.rail
        label(rail,'Память',19,DARK,True).pack(anchor='w',padx=px(19),pady=(px(20),px(4)))
        self.scope_text=label(rail,'',13,MUTED)
        self.scope_text.pack(anchor='w',padx=px(19))
        box(rail,LINE,height=1).pack(fill='x',padx=px(19),pady=(px(16),0))
        bottom=box(rail)
        bottom.pack(side='bottom', fill='x',padx=px(18),pady=px(15))
        self.memory_btn=button(bottom,'Показать память',lambda:self.send('/memory'),PALE,ACCENT,'#CAEBDC',13)
        self.memory_btn.pack(fill='x')
        panel,self.memory = styled_text(rail)
        panel.pack(fill='both', expand=True)

    def show_memory(self, settings, rows):
        m=self.memory
        clear(m)
        for tag in m.tag_names():
            if tag.startswith('link_'):
                m.tag_delete(tag)
        m.configure(cursor='arrow')
        self.scope_text.configure(text=dialog.SCOPES[self.scope])
        write(m,'СТИЛЬ ОТВЕТА','label')
        for key, title in dialog.STYLE.items():
            if key in settings:
                write(m,title,'key')
                write(m,dialog.describe(settings[key]),'meta')
        if not settings:
            write(m,'Нет особых настроек','meta')
        if self.private:
            write(m,'ПРИВАТНЫЙ РЕЖИМ','label')
            write(m,'Стиль сохранён. Доступ к фактам и планам отключён.','info')
        else:
            for kind,title in [('fact','ФАКТЫ'),('plan','ПЛАНЫ')]:
                group=[r for r in rows if r['kind']==kind]
                write(m,title,'label')
                if not group:
                    write(m,'Нет записей','meta')
                for i,r in enumerate(group):
                    key=r['record_key']
                    write(m,key[0].upper()+key[1:],'key')
                    write(m,r['value'],'body')
                    if kind=='plan':
                        write(m,dialog.LABELS[r['status']]+(' · до '+r['due'] if r['due'] else ''),'meta')
                    if r['scope']!=self.scope:
                        write(m,'Из области «'+dialog.SCOPES[r['scope']]+'»','meta')
                    else:
                        tag=f'link_{kind}_{i}'
                        m.tag_configure(tag,foreground=ACCENT,underline=1)
                        cmd=f'/record-history {kind} {key}'
                        m.tag_bind(tag,'<Button-1>',lambda e,s=cmd:self.send(s))
                        m.tag_bind(tag,'<Enter>',lambda e:m.configure(cursor='hand2'))
                        m.tag_bind(tag,'<Leave>',lambda e:m.configure(cursor='arrow'))
                        write(m,'История версий · '+str(r['version']),'meta',(tag,))
        m.yview_moveto(0)

    def hint_state(self,event=None):
        if self.entry.edit_modified():
            self.entry.edit_modified(False)
        if self.entry.get('1.0','end-1c'):
            self.hint.place_forget()
        else:
            self.hint.place(x=px(18), y=px(15))

    def select_all(self,event):
        self.entry.tag_add('sel','1.0','end-1c')
        return 'break'

    def enter(self,event):
        if event.state & 1:
            return None
        self.submit()
        return 'break'

    def submit(self):
        if not self.busy:
            self.send(self.entry.get('1.0','end-1c'), typed=True)

    def toggle_private(self):
        self.send('/normal' if self.private else '/private')

    def feed(self,text,tag):
        if not text:
            return
        self.home.pack_forget()
        if not self.log_box.winfo_manager():
            self.log_box.pack(fill='both',expand=True)
        write(self.log,text,tag)
        self.log.see('end')

    def send(self,line,typed=False):
        if self.busy or not line.strip():
            return
        line=line.strip()
        if len(line)>6000 or '\x00' in line:
            messagebox.showwarning('Сообщение','Введите до 6000 символов без нулевых байтов.')
            return
        self.busy=True
        self.last=line
        self.go.configure(state='disabled')
        if typed:
            self.entry.delete('1.0','end')
        self.entry.configure(state='disabled')
        self.status.configure(text='Обработка запроса…')
        if line.lower().split()[0] not in ('/private','/normal','/scope','/new','/resume'):
            titles={'/why':'Почему так?', '/memory':'Память', '/help all':'Все команды'}
            shown=titles.get(line,line)
            if line.startswith('/record-history '):
                shown='История версий · '+line.split()[-1]
            self.feed(shown,'user')
        self.session.commands.put(line)

    def ask(self,title,action,details,destructive=False):
        root=self.root
        win=self.modal=tk.Toplevel(root)
        win.withdraw()
        win.title('TrustCraft  ·  Подтверждение')
        win.transient(root)
        win.configure(bg=WHITE)
        w,h=min(px(520),root.winfo_width()-20),min(px(490),root.winfo_height()-20)
        win.geometry(f'{w}x{h}+{max(0,root.winfo_rootx()+(root.winfo_width()-w)//2)}'
                     f'+{max(0,root.winfo_rooty()+(root.winfo_height()-h)//2)}')
        win.minsize(min(w,px(385)),min(h,px(265)))
        label(win,'MRG   /   ПРОВЕРКА ИЗМЕНЕНИЙ' if action=='Сохранить' else 'TRUSTCRAFT',
              12,ACCENT,True).pack(anchor='w',padx=px(20),pady=(px(17),px(6)))
        label(win,title,20,DARK,True).pack(anchor='w',padx=px(20))
        buttons=box(win,BG)
        buttons.pack(side='bottom',fill='x')
        result=False
        def finish(ok=False):
            nonlocal result
            result=ok
            win.destroy()
        button(buttons, action, lambda:finish(True), '#A33529' if destructive else ACCENT
               ).pack(side='right',padx=px(15),pady=px(12))
        cancel=button(buttons,'Отмена',finish,WHITE,DARK,LINE)
        cancel.pack(side='right')
        panel,t=styled_text(win)
        panel.pack(fill='both',expand=True)
        for tag,text in details:
            write(t,text,tag)
        t.yview_moveto(0)
        win.bind('<Escape>',lambda e:finish())
        win.protocol('WM_DELETE_WINDOW',finish)
        win.deiconify()
        if not win.winfo_viewable():
            win.wait_visibility()
        win.grab_set()
        cancel.focus_set()
        root.wait_window(win)
        self.modal=None
        return result

    def switch(self):
        if self.busy:
            return
        path = ROOT/'data'/('trustcraft.db' if self.demo else 'demo.db')
        if not path.is_file():
            messagebox.showwarning('База не найдена',f'Файл не найден.\n{path}')
            return
        detail = ('Будут видны ваши личные настройки, факты и планы. Перед показом экрана оставьте демобазу.'
                  if self.demo else 'Откроется демонстрационная база.')
        if self.ask('Открыть '+path.name+'?', 'Открыть',
                    [('body',detail),('info','Откроется новый чат. Черновик и приватная переписка будут потеряны.')]):
            self.next_path=path
            self.switching=True
            self.busy=True
            self.session.commands.put('/exit')

    def confirm(self,kind,prompt,proposal,text):
        if kind!='search' and text:
            self.answer(text)
        self.confirming=True
        self.status.configure(text='Ожидается ваше решение')
        decision=False
        try:
            decision=self.ask(*decision_details(kind,prompt,proposal,text), destructive=kind=='delete')
        finally:
            self.session.decisions.put(decision)
            self.confirming=False
            self.status.configure(text='Обработка запроса…')

    def answer(self,text):
        if not text:
            return
        if self.last.startswith('/record-history '):
            text=format_versions(text)
        before, sep, after = text.partition('TrustCraft>')
        if sep:
            self.feed(before.strip(),'info')
            self.feed('TrustCraft','name')
            self.feed(after.strip(),'body')
        elif text.startswith(('ОШИБКА', 'Не удалось', 'MRG:')):
            self.feed(text,'warning')
        elif text.startswith(('Сохранено.', 'Отменено.')):
            self.feed(text,'good')
        else:
            self.feed(text,'body')

    def ready(self,scope,private,settings,rows,text):
        cmd = self.last.lower().split()[0] if self.last else ''
        reset = (not self.started or scope!=self.scope or private!=self.private
                 or cmd in ('/private','/normal','/new')
                 or text.startswith(('Восстановлена сессия:', 'Удалена: True')))
        self.started=True
        self.scope,self.private=scope,private
        self.title.configure(text=dialog.SCOPES[scope]+('  ·  Приватно' if private else ''))
        self.privacy.configure(text='Обычный чат' if private else 'Приватный чат',
                               bg=MINT if private else SELECT,fg=NAV if private else WHITE)
        for key,b in self.navs.items():
            b.configure(bg=SELECT if key==scope else NAV,fg=MINT if key==scope else '#CADEDF')
        self.show_memory(settings,rows)
        self.entry.configure(state='normal')
        if reset:
            clear(self.log)
            self.entry.delete('1.0','end')
            self.home_view(settings,rows)
            if cmd=='/resume' or cmd=='/delete-session':
                self.answer(text)
        else:
            self.answer(text)
        self.last=''
        self.busy=False
        self.go.configure(state='normal')
        self.status.configure(text=('RAM' if private else 'SQLite')+'  ·  '+chat.MODEL+
                               '  ·  Enter — отправить')
        self.entry.focus_set()

    def poll(self):
        try:
            event,*args=self.session.events.get_nowait()
        except queue.Empty:
            self.root.after(45,self.poll)
            return
        if event=='ready':
            self.ready(*args)
        elif event=='confirm':
            self.confirm(*args)
        elif event=='failure':
            messagebox.showerror('Остановка TrustCraft',args[0],parent=self.root)
        elif event=='end':
            self.stopped=True
            self.root.destroy()
            return
        self.root.after(15,self.poll)

    def close(self):
        if self.modal is not None:
            self.modal.destroy()
        elif not self.busy:
            self.send('/exit')
        elif not self.switching and messagebox.askyesno('TrustCraft','Идёт обработка. Закрыть окно?',
                                                       default='no',parent=self.root):
            self.root.destroy()


def main():
    if sys.platform=='win32':
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    path=ROOT/'data'/'demo.db'
    if not path.is_file():
        alert('Нет демонстрационной базы. Положите demo.db в папку data рядом с chat.py.\n'
              'Личная база не открывалась.')
        return
    while path:
        root=tk.Tk()
        window=Window(root,path)
        def error(exc, value, tb):
            alert(f'Ошибка интерфейса · {exc.__name__}\n{value}')
            root.destroy()
        root.report_callback_exception=error
        root.mainloop()
        path=window.next_path if window.stopped else None


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        alert(f'Не удалось запустить TrustCraft.\n{type(exc).__name__} · {exc}')
