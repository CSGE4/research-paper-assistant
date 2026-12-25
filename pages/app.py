"""文献问答页面（Streamlit 多页面应用的兼容入口）。

真正的页面已经合并到 web.py 的 render_console()（单页五页签，对齐 FastAPI 控制台）。
这里保留一个薄入口，保证旧地址 /app 打开时看到的是同一个页面；
入口在 web.py 里通过 `if __name__ == "__main__"` 触发，import 时不会自动执行。
"""

from web import render_console

render_console()
