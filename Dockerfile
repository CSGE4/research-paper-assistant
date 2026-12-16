# syntax=docker/dockerfile:1.7
# ↑ 这一行必须是文件的第一行，否则会被当成普通注释丢掉。
#   声明的目的是启用较新的 Dockerfile 前端，下面 pip 那段才能用 --mount=type=cache；
#   没有它 pip 每次都从头下依赖，改一行代码要等好几分钟。

# =============================================================================
# 文献助手（research-paper-assistant）镜像
#
# 这个项目有两个可跑的服务，共用同一份代码和同一套配置：
#   1) FastAPI         —— fastapi_web.py，默认启动这个；/ 会跳转到 /ui/ 前端控制台，
#                         同时提供 /docs 和全部业务接口
#   2) Streamlit 页面  —— web.py + pages/app.py，旧主界面，用 APP=streamlit 切换
#
# 一份 Dockerfile 同时支持两者，靠运行时环境变量 APP 选择，见文件最后的 CMD。
#
# 构建：docker build -t paper-assistant .
# 运行（默认 FastAPI，打开 http://localhost:8000/ 自动进入控制台）：
#   docker run --rm -p 8000:8000 --env-file .env paper-assistant
# 换回 Streamlit：
#   docker run --rm -p 8501:8501 -e APP=streamlit -e PORT=8501 --env-file .env paper-assistant
#
# 构建前必须确认 .dockerignore 存在：Dockerfile 里是 COPY . .，
# 没有它 .env 里的三个 API 密钥会被打进镜像。
# =============================================================================

# -----------------------------------------------------------------------------
# 基础镜像
#
# 用 python:3.13-slim-bookworm 而不是 alpine，原因很具体：
#   chromadb 依赖 onnxruntime，numpy / scikit-learn 也都是预编译的 manylinux 轮子。
#   这些轮子是按 glibc 编的，alpine 用的是 musl，装上去要么报错要么被迫从源码编译
#   （scikit-learn 从源码编在容器里要十几分钟）。Debian slim 能直接用轮子。
#
# 版本钉在 3.13 是因为本机实测环境是 Python 3.13.1，避免换大版本重新踩一遍兼容性。
# -----------------------------------------------------------------------------
FROM python:3.13-slim-bookworm

# -----------------------------------------------------------------------------
# 进程级环境变量
#
# PYTHONUNBUFFERED=1
#   不缓冲 stdout。不设的话日志会卡在缓冲区里，docker logs 看不到实时输出，
#   排查「为什么卡住了」的时候会很痛苦。
#
# PYTHONDONTWRITEBYTECODE=1
#   不生成 __pycache__。镜像里的 .pyc 只会让层变大，而且容器里也不需要它加速。
#
# PIP_NO_CACHE_DIR / PIP_DISABLE_PIP_VERSION_CHECK
#   装完就把轮子删掉，别在镜像里留一份；也不要在每次构建时去查新版本。
#
# PYTHONPATH=/app
#   保证 `app` 这个包能被 import 到。工作目录是 /app，其实不加也能找到，
#   但显式写出来可以挡住「从别的目录执行命令」这种意外。
# -----------------------------------------------------------------------------
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app

# -----------------------------------------------------------------------------
# 系统依赖
#
# 只装一个 libgomp1：onnxruntime（chromadb 的依赖）运行时要 OpenMP 的运行时库，
# Debian slim 里没有。不装的话 import chromadb 会报
#   ImportError: libgomp.so.1: cannot open shared object file
#
# 不装 curl / wget：健康检查用 python 自己发请求（见文件末尾的 HEALTHCHECK），
# 少一个包就少一份要维护的攻击面。
#
# rm -rf /var/lib/apt/lists/* 必须在同一条 RUN 里，否则列表会被存进上一层，
# 镜像白胖几十兆。
# -----------------------------------------------------------------------------
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# 非 root 用户
#
# 固定 uid=10001：挂载宿主机目录时，权限按 uid 对，写死才可预期。
# 用 root 跑容器没必要——这个应用不需要任何特权操作，只需要能读写自己的目录。
# -----------------------------------------------------------------------------
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --shell /bin/bash appuser

WORKDIR /app

# -----------------------------------------------------------------------------
# 依赖层
#
# 单独先 COPY requirements.txt 再装依赖，是为了利用层缓存：
#   requirements.txt 没变 → 这条 RUN 直接命中缓存，改代码不会重装几分钟的依赖。
# 如果把 COPY . . 放在前面，任何一行代码改动都会让依赖重装一遍。
#
# PIP_INDEX_URL 做成构建参数，方便换镜像源：
#   docker build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple .
# 大陆网络直连 pypi.org 经常几十 KB/s，换镜像能把构建时间从十几分钟压到两三分钟。
# -----------------------------------------------------------------------------
ARG PIP_INDEX_URL=https://pypi.org/simple
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --index-url "${PIP_INDEX_URL}" -r requirements.txt

# 关于体积：最终镜像大概 1.5～2 GB，这是正常值，不是没优化。
#   chromadb + onnxruntime、scikit-learn、pandas、numpy、streamlit 全都是重依赖，
#   torch 没进来已经算小了。期望里不要按「几十兆」去想。
#   不用多阶段构建，是因为这里没有编译步骤——依赖全是预编译轮子，
#   多阶段只能搬走 pip 缓存（已经用 --mount 和 PIP_NO_CACHE_DIR 处理掉了）。
#
# 关于平台：在 Apple Silicon / arm64 机器上构建出来的是 arm64 镜像，
# 部署到 x86 服务器会跑不起来（或者靠模拟慢十倍）。要指定架构：
#   docker build --platform linux/amd64 -t paper-assistant .

# -----------------------------------------------------------------------------
# 应用代码与数据
#
# 这里一次把所有东西拷进来，.dockerignore 负责挡掉不该进镜像的：
#   .env          密钥，绝对不能进镜像（下面「配置」那节有说明）
#   .git          23 MB 的历史，运行时用不到
#   测评题集/      2.3 MB 的评测脚本和数据，运行时用不到
#   tests/        回归脚本，运行时用不到
#   __pycache__   本机编译出来的字节码，跟镜像里的路径对不上，反而可能惹麻烦
#
# 下面这些数据文件是【有意】打进镜像的，因为这个项目要能「开箱即用」：
#   chroma/                 向量库（7 篇论文、976 个文本块，约 11 MB）
#   bm25.pkl                BM25 分词结果与块归属（1.2 MB）
#   embedding.json          页级向量，入库时查重用（4 MB）
#   chroma_structured.json  结构化抽取结果（2 MB）
#   md5.txt                 已入库文件指纹
# 没有这些，容器起来是个空知识库，必须先自己传论文才能提问——那样镜像就失去了意义。
#
# --chown 直接拷成 appuser 所有，省掉一次 chown -R（递归改属主那一层也会让镜像变大）。
# 但它只改「拷进来的文件和目录」，不改路径上的 /app 本身——/app 是上面 WORKDIR 建的，
# 属于 root。所以下面必须单独改一次这一层目录，否则以 appuser 运行时在 /app 下
# 一个文件都建不出来：问答第一句要建 sqlite.db（LangGraph 的会话记忆），
# sqlite3.connect() 直接抛 unable to open database file。
# 症状很有迷惑性：首页能打开、能看文献列表（那些只读），一问就报错。
# 只改 /app 这一层，不递归，体积开销可以忽略。
# -----------------------------------------------------------------------------
COPY --chown=appuser:appuser . .
RUN chown appuser:appuser /app

# -----------------------------------------------------------------------------
# 运行期环境变量
#
# APP  选择跑哪个服务：api（默认，FastAPI + /ui/ 控制台）或 streamlit
# PORT 监听端口。不设时按服务给默认值：FastAPI 用 8000，Streamlit 用 8501（见文件末尾 CMD）。
#      显式传 -e PORT= 时以传入值为准，两种服务都认。
#
# STREAMLIT_SERVER_* 这几个是 Streamlit 在容器里必须调的东西（默认跑 FastAPI 时用不到，
# 只有 APP=streamlit 时才生效，留着不影响）：
#   headless=true           不尝试打开浏览器（容器里没有浏览器，不设会报错并退出）
#   address=0.0.0.0         监听所有网卡。只监听 127.0.0.1 的话宿主机连不进来
#   file_watcher_type=none  关掉文件监视。容器的文件系统不触发 inotify，
#                           留着只是白占内存（免费/小内存机器上这点内存很值钱）
#   gatherUsageStats=false  不往 Streamlit 上报使用统计
# -----------------------------------------------------------------------------
ENV APP=api \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# 8000 给 FastAPI（默认），8501 给 Streamlit。两个都声明，方便按需 -p。
# （EXPOSE 只是文档性质，真正决定能不能访问的是 docker run -p）
EXPOSE 8000 8501

# -----------------------------------------------------------------------------
# 配置从哪来（重要）
#
# 代码里所有配置都由 app/core/settings.py 读：优先读环境变量，其次读 /app/.env。
# 也就是说【容器里不需要 .env 文件】，用 --env-file 传进去就行：
#
#   docker run --env-file .env ...
#
# 而 .env 已被 .dockerignore 挡住，不会被打进镜像。为什么必须这样：
#   1) 镜像会被推送、拉取、缓存，密钥一旦进镜像就等于永久泄露，删都删不干净
#      （还得重写所有历史层）。.env 里是 DASHSCOPE_API_KEY / deepseek_api_key /
#      tavily_api_key 三个真金白银的 key。
#   2) 同一个镜像要能部署到不同环境，配置跟着镜像走就没法换。
#
# 生产环境更推荐用 Docker secrets 或编排平台的环境变量注入，这次用 --env-file
# 是为了本地和演示方便。
#
# 反过来，如果你【想】把 .env 打进去（只用于自己机器上的一次性演示），
# 从 .dockerignore 里删掉 .env 那一行即可——但那等于把密钥写进了镜像，别推到任何仓库。
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# 数据持久化
#
# 默认不声明 VOLUME。原因是 VOLUME 会让每次 docker run 自动创建匿名卷，
# 看起来数据「留着」，实际换个容器就找不到了，比没用更迷惑。
#
# 需要保留上传的论文和会话记忆时，推荐把数据统一指到一个挂载点：
#
#   docker run -e persist_directory=/data/chroma \
#              -e sqlite_path=/data/sqlite.db \
#              -v paper_data:/data ...
#
# 这两个键本来就在配置文件里（见 app/core/settings.py 的 pathsetting），
# 是设计成可改的，容器里正好用上。
#
# 为什么不用「直接把 /app/chroma 挂出来」这种更省事的写法：
#   挂【命名卷】（-v paper_data:/data）时，Docker 会把镜像里的内容复制进新卷，
#   内置的 7 篇论文还在，行为符合直觉。
#   挂【宿主机空目录】（-v D:\empty:/app/chroma）时不会复制，容器看到的是空库，
#   表现就是「明明镜像里有数据，一挂载全没了」。两者行为不同，很容易踩。
#
# sqlite.db 是【文件】不是目录，单独挂一个文件在不同平台（尤其 Windows/WSL）
# 行为不一致，所以才用「改 sqlite_path 指到目录里」的办法避开。
# -----------------------------------------------------------------------------

USER appuser

# -----------------------------------------------------------------------------
# 健康检查
#
# 用 python 的 urllib 而不是 curl，省掉一个系统包。
# 两个服务的健康端点不一样：
#   FastAPI     GET /health           → 默认，顺带检查向量库块数
#   Streamlit   GET /_stcore/health   → 服务起来就返回 ok
#
# 端口默认值和 CMD 保持一致：显式设了 PORT 就用 PORT，否则 FastAPI 8000 / Streamlit 8501。
#
# start-period 给 90 秒：容器启动时要加载 BM25 索引、打开 Chroma、初始化 jieba
# 分词词典，实测冷启动 10~20 秒，给足余量避免被误判成不健康。
# -----------------------------------------------------------------------------
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import os,urllib.request; a=os.environ.get('APP','api'); p=os.environ.get('PORT') or ('8501' if a=='streamlit' else '8000'); c='/_stcore/health' if a=='streamlit' else '/health'; urllib.request.urlopen('http://127.0.0.1:'+p+c,timeout=4)"

# -----------------------------------------------------------------------------
# 启动
#
# 用 exec 形式 + sh -c 是为了让 python 进程成为 PID 1 的直接子进程：
#   - exec 会让 python 顶替 sh，docker stop 发的 SIGTERM 能直达 python，
#     容器能干净退出；不 exec 的话信号被 sh 吞掉，每次都要等 10 秒被 SIGKILL
#   - 用 exec 形式（JSON 数组）而不是 shell 形式：shell 形式会让 Docker 在命令外面
#     再套一层 /bin/sh -c，等于多一层进程；而且 $APP / $PORT 由谁展开会变得不清晰。
#     这里自己起一层 sh 就是为了做条件分支，变量由它展开，写错引号一眼能看出来。
#
# 工作目录必须是 /app：项目里所有路径配置（chroma、bm25.pkl、md5.txt…）都是
# ./ 开头的相对路径，相对的是【启动时的工作目录】。换个目录启动不会报错，
# 而是在别处新建一套空库，表现得像「数据丢了」。WORKDIR /app 已经保证这一点，
# 这里再说明一次，是因为这个坑在本地已经踩过。
#
# 默认分支是 FastAPI：uvicorn 起 fastapi_web:app，浏览器打开 / 会 307 到 /ui/ 控制台；
# 只有显式 APP=streamlit 时才走 Streamlit。端口用 ${PORT:-8000} / ${PORT:-8501}，
# 没传 PORT 时两种服务各用自己惯例端口，不会互相串。
#
# Streamlit 那边端口用 --server.port 传（环境变量 STREAMLIT_SERVER_PORT 也可以，
# 但命令里传更直观，和 docker run -e PORT= 的语义一致）。
#
# 为什么这一行写得这么长、不用反斜杠折行：
#   反斜杠续行是 Dockerfile 的语法，字符串里的反斜杠换行却不是合法 JSON。
#   折行版本能跑是依赖解析器的处理顺序，很容易在换个构建器/工具链时坏掉，
#   而且肉眼完全看不出来。写成单行虽然丑，但 json 解析一定过——已经用
#   json.loads() 校验过。
# -----------------------------------------------------------------------------
CMD ["sh", "-c", "if [ \"$APP\" = \"streamlit\" ]; then exec python -m streamlit run web.py --server.port \"${PORT:-8501}\" --server.address 0.0.0.0; else exec python -m uvicorn fastapi_web:app --host 0.0.0.0 --port \"${PORT:-8000}\"; fi"]
