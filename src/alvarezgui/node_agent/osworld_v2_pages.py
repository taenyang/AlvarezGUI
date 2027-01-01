"""Read-only initial public tab checks for the pinned V2.1 release."""
from urllib.parse import urlsplit

from alvarezgui.node_agent.runtime import RuntimeOperationError


PUBLIC_TABS = {
    '041': ('github.com',),
    '009': ('taoyds.github.io',), '011': ('investmentpolicy.unctad.org',),
    '017': ('google.com',), '033': ('lifelong-robot-learning.github.io',),
    '036': ('openai.com',), '074': ('os-world.github.io', 'toolathlon.xyz'), '075': ('www.figma.com',),
}


def public_tab_status(page):
    """Classify a loaded tab without exporting its text, title or URL."""
    return page.evaluate('''() => {
        if (document.querySelector('#main-frame-error')) return 'browser_error';
        if (document.querySelector('#challenge-running, #challenge-stage') ||
            /just a moment|attention required/i.test(document.title)) return 'challenge';
        if (/access denied|privacy error|error 40[134]/i.test(document.title)) return 'access_error';
        if (document.readyState !== 'complete') return 'loading';
        if ((document.body?.innerText.trim().length || 0) <= 40) return 'short_text';
        return 'ready';
    }''')


def inspect_public_tabs(env, task, *, details=None, render=None):
    """Inspect already-open tabs, not a separate request through curl. Never save page contents."""
    from playwright.sync_api import sync_playwright
    expected = PUBLIC_TABS[task]
    checks = {host: 'target_missing' for host in expected}
    with sync_playwright() as driver:
        browser = driver.chromium.connect_over_cdp(f'http://{env.vm_ip}:{env.chromium_port}', timeout=15000)
        for context in browser.contexts:
            for page in context.pages:
                url = urlsplit(page.url)
                host = url.hostname
                if task == '017':
                    if host not in ('google.com', 'www.google.com') or not url.path.startswith('/maps'):
                        continue
                    host = 'google.com'
                # The official 074 URL redirects to the archived OSWorld v1 site.
                if task == '074' and host == 'osworld-v1.xlang.ai':
                    host = 'os-world.github.io'
                if url.scheme != 'https' or host not in checks:
                    continue
                if checks[host] != 'ready':
                    checks[host] = public_tab_status(page)
                    if render is not None and task in ('011', '075'):
                        # A canvas-heavy page may have little text. This is diagnostic
                        # evidence only, not a replacement for the public tab check.
                        render[host] = page.evaluate('''() => {
                            const large = selector => [...document.querySelectorAll(selector)].some(el => {
                                const r = el.getBoundingClientRect();
                                return Math.min(innerWidth, r.right) - Math.max(0, r.left) >= 320 &&
                                    Math.min(innerHeight, r.bottom) - Math.max(0, r.top) >= 200 &&
                                    el.checkVisibility({checkOpacity:true, checkVisibilityCSS:true});
                            });
                            return {canvas: large('canvas'), frame: large('iframe'),
                                accessNotice: /access denied|forbidden|request blocked|403 error|verify you are human/i
                                    .test(document.body?.innerText || '')};
                        }''')
                        if render[host]['accessNotice'] and checks[host] == 'ready':
                            checks[host] = 'access_error'
    if details is not None:
        details.update(checks)
    return {host: status == 'ready' for host, status in checks.items()}


def require_public_tabs(env, task):
    """Fail allocation before the first policy call; never send page data to the policy."""
    if task not in PUBLIC_TABS:
        return
    details, render = {}, {}
    try:
        checks = inspect_public_tabs(env, task, details=details, render=render)
    except Exception:
        # Playwright errors can include full URLs and page contents.
        raise RuntimeOperationError('OSWorld 2.1 public tab inspection failed') from None
    for host in PUBLIC_TABS[task]:
        if checks.get(host) is not True:
            status = details.get(host)
            if status not in ('target_missing', 'browser_error', 'challenge', 'access_error', 'loading', 'short_text'):
                status = 'unverified'
            raise RuntimeOperationError(f'OSWorld 2.1 public tab not ready: {host} ({status})')
        if task == '075' and not render.get(host, {}).get('canvas'):
            raise RuntimeOperationError('OSWorld 2.1 design canvas not visible')
