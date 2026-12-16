"""HTTP 接口层的装配：创建 app，把 app/api/router.py 里的路由挂上去。

━━ 怎么启动 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    必须在项目根目录执行（app/config.py 里全是 ./ 开头的相对路径，
    换个目录启动不会报错，但会在别处新建一套空库，看起来像「数据丢了」）：

        uvicorn fastapi_web:app --reload

    fastapi_web:app 的意思是「模块 fastapi_web 里那个叫 app 的变量」，
    所以下面那个变量名不能随便改，改了启动命令也得跟着改。

    自动生成的交互文档：http://127.0.0.1:8000/docs
    OpenAPI 原始 JSON： http://127.0.0.1:8000/openapi.json

━━ 四层分工 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    fastapi_web.py      装配——造 app、挂路由；CORS、中间件、异常处理也在这里加
    app/api/router.py   接口——解析请求、调业务、把结果变成 JSON 或 SSE
    app/api/schemas.py  契约——请求体有哪些字段、哪些字段合法
    app/                业务——检索在 app/rag/，问答在 app/agent/，抽取在 app/extract/

━━ 为什么入口要和路由分开 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    接口一多，入口文件就变成一眼看不到头的路由列表，而「装配」和「实现接口」
    是两件不同的事：前者关心全局（中间件顺序、异常处理、跨域），
    后者关心单个接口的入参出参。混在一起时，加一个全局中间件要在几百行路由里翻位置。
    拆开之后测试也能直接拿 router 挂到一个临时 app 上，不依赖入口文件。

━━ 以后要加东西，加在哪 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    新的接口              app/api/router.py 里加 @router.get/post
    新的请求字段          app/api/schemas.py
    允许浏览器跨域访问   本文件里 app.add_middleware(CORSMiddleware, ...)
                          （注意：必须在 include_router 之前或之后都行，
                            但要在 uvicorn 真正 startup 之前）
    给所有接口加日志/计时 本文件里 @app.middleware("http")
    全局异常兜底          本文件里 @app.exception_handler(Exception)
"""

from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from app.api.router import router
from app.core.settings import setting

# 创建应用。这三个参数只影响 /docs 页面上显示的标题、版本、描述，
# 不参与任何业务逻辑。
#
# 它们的值来自 .env（经 app/core/settings.py 的 pydantic 模型）：
#   title / version / description 三个键都可以在 .env 里覆盖；
#   不写就用 settings.py 里的默认值。设成必填的后果是 .env 少一行就整个 app
#   import 失败——为了一个文档标题起不来不值，所以那三个字段带默认值。
app = FastAPI(
    title=setting.web.title,
    version=setting.web.version,
    description=setting.web.description,
)

# 前端控制台的静态目录：固定在 fastapi_web.py 同级的 static/ 下。
# 用 __file__ 定位，跟从哪个目录启动无关（和 .env 从 APP_ROOT 读是同一个思路）。
STATIC_DIR = Path(__file__).resolve().parent / "static"


# 根路径直接跳到前端控制台。
# 必须写在 include_router 之前：FastAPI 按注册顺序匹配，先注册的 "/" 会遮蔽
# router.py 里那条 "/" → /docs 的跳转（/docs 本身不受影响，仍可直接访问）。
@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/ui/")


# /ui 下托管前端静态文件；html=True 让 /ui/ 自动返回 index.html。
# 页面里的接口请求都是相对路径，和后端同源，不需要额外配 CORS。
app.mount("/ui", StaticFiles(directory=STATIC_DIR, html=True), name="ui")

# 把 router 里注册的所有路由复制到 app 上。
# 这一步是「复制」不是「引用」：include_router 执行完之后，app 自己持有一份路由表，
# 之后再往 router 里加路由不会自动同步——所以新增接口要重启进程才看得到
# （--reload 模式会自动重启，非 reload 模式要手动重启）。
#
# 这里没有传 prefix 和 tags：
#   prefix   路径本身已经是 /search、/chat 这种扁平结构，加前缀反而改变对外 URL
#   tags     6 个接口分不出有意义的分组；等拆成「检索」「问答」两个 router 时再加，
#            那时 /docs 页面会按 tag 折叠成两组
app.include_router(router)
# 放在文件最后面
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "fastapi_web:app",
        host="127.0.0.1",
        port=8001,
        reload=True
    )
