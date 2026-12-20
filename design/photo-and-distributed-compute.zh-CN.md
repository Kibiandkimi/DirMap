# 拍摄地图识别增强与分布式算力节点设计（2026-12-20）

## 1. 拍摄地图识别与泛化增强

### 1.1 面临的问题

手机拍摄的纸质定向地图（例如 `OrientEnhance.zip` 中三张 HUAWEI nova 16 拍摄的 `.heic` 折痕地图）与数字导出图存在五类系统性差异：

1. **格式与扩展名**：手机原图常为 `.heic` / `.heif` / `.webp`（部分机型还会以 `.heic` 扩展名保存 JPEG 载荷），原有上传入口仅允许 `.jpg/.jpeg/.png`。
2. **光照偏色与折痕阴影**：环境光导致白纸呈冷蓝灰（如 BGR `[229, 189, 182]`），折痕处亮度骤降 40–85 级；原有全局白平衡（`legend.neutral`，最大增益 1.15）既无法修正空间不均阴影，也会放弃大色偏原图。
3. **无 EXIF 旋转标记的横拍/倒拍**：平放俯拍时 EXIF Orientation 常为 `1`（TopLeft），而纸图本身顺时针或逆时针偏转了 90°/180°/270°。
4. **印刷油墨色域偏移**：CMYK 打印与手机 ISP 将 IOF 紫色课程标记还原为暗红褐/酒红色（`R-G` 显著但 `B-G` 较小，折痕阴影中绝对亮度进一步衰减），原有亮紫阈值几乎漏检全部检查点圈。
5. **图幅外元素干扰**：标准定向课程纸图常附带直角网格状 IOF 检查点说明表、指北针与标题；方格单元易被误检为圆圈，空白纸缘折痕也会扩大配准范围。

### 1.2 通用化方案（不引入按图特判）

新增模块 `dirmap/photo_sheet.py`，并接入 `image_metadata.py`、`images.py`、`vision.py`、`service.py`、`app.py` 与前端编辑器：

- **格式兼容**：按魔数识别 JPEG/PNG/WebP/HEIF（含 ISO BMFF `ftyp`/`ispe` 解析与 `pillow-heif`/`heif-convert`/`magick`/`sips`/`ffmpeg` 降级解码）；上传入口与前端文件选择器支持 `.jpg/.jpeg/.png/.webp/.heic/.heif`。
- **拍摄纸张检测（`is_photographed_sheet`）**：统计低彩度纸面像素的色偏、暗度与纯白像素占比；全部 9 张数字回归图及其 36 份损坏副本（缩放/JPEG 55/白边）均返回 `False`，数字图路径保持零回归。
- **三尺度纸面平场校正（`normalize_photographed_sheet`）**：基于反射率-光照模型 $I = R \cdot L$，仅以纸面色度像素做三尺度归一化高斯卷积估计光照场 $L(x, y, c)$——粗尺度平滑跨越大片操场/绿地/屋顶而不漂白地图颜色，中尺度消除渐变暗角，细尺度仅在纯白纸区抹平折痕阴影。
- **自动扶正（`detect_sheet_rotation`）**：结合两条独立物理线索——① 细蓝色磁北线方向（区分 0°/180° 与 90°/270°）；② 去除长直线表框后的课程油墨与灰度图并行 Tesseract 方向评分（要求明显置信度优势才旋转，默认不误转）。旋转角度记录在 `sourceImage.autoRotationDeg`，并通过精确的 `workingToSource` 映射保持与原图坐标可逆，同时将扶正平场后的 `working.jpg` 供编辑器与配准叠层使用。
- **光照不变印刷课程油墨与说明表屏蔽**：`printed_course_mask` 使用相对色度 $(R-G)/R \ge 0.20$ 且 $B \ge G-16$（与 $G \gg B$ 的棕色等高线清晰分离），折痕阴影中的检查点圈仍可完整检出；`detect_control_table_mask` 识别白底多交叉点直角网格并屏蔽 IOF 检查点说明表；`photographed_map_body` 结合彩度与高频锐边分离地图本体与折痕纸缘。
- **零 Schema 升级**：不修改 `TERRAIN_SCHEMA` 与 `ROUTING_SCHEMA`，已发布的课堂课程链接不受影响。

---

## 2. 本机性能优化（服务器与算力节点共同受益）

在不改变任何数字图识别与最短路数值结果的前提下，对热点路径做精准优化：

- **OCR 并行化与去重（`dirmap/ocr.py`）**：改为内存 PNG 管道直传 `tesseract stdin stdout`（附 `OMP_THREAD_LIMIT=1` 避免 OpenMP 线程竞争），跨控制点使用 `ThreadPoolExecutor` 并行识别，并对完全一致的裁剪掩膜去重。
- **磁北线霍夫加速（`dirmap/vision.py`）**：向 `HoughLinesP` 输入去除大水体内部后的细蓝线掩膜，避免湖面像素占据累加器投票。
- **圆心精修与候选筛选向量化（`dirmap/vision.py`）**：`refine_circle` 的 360 射线游程提取改为整矩阵 NumPy 运算，`ring_candidates` 预计算三角函数并向量化粗筛。
- **等高线追踪（`dirmap/contours.py`）**：消除 `trace_lines` 中数十万次 Python `lambda` 键调用。
- **C++ 最短路内核（`dirmap/shortest_paths.cpp`、`dirmap/native.py`）**：将 `std::priority_queue` 升级为缓存友好的 4-ary 最小堆，解除原有硬编码 `2` 线程上限（按 `DIRMAP_THREADS` 或 `min(cpu_count, 8)` 扩展）。
- **CP-SAT 与全局配准 FFT 并行（`dirmap/exact.py`、`dirmap/global_registration.py`）**：CP-SAT 工作线程按核心数自动扩展至最多 8；全局配准 `_correlate` 在多核大内存节点上并行计算多姿态 FFT 互相关，而在 2 核 892 MiB 小内存服务器上自动保持单线程以防内存溢出。

---

## 3. 分布式算力卸载（Pull 模式算力节点）

### 3.1 架构设计（`dirmap/cluster.py`、`dirmap/jobs.py`、`tools/compute_worker.py`）

针对 2 核 892 MiB Azure 服务器性能受限、而本机（16 线程 Ryzen 7 5700U / 12 GiB）与 MacBook Air（Apple M4 10 核 / 16 GiB）均位于 NAT 后且在 Tailscale 网络内的实际情况，采用**主动拉取（Pull）+ 租约容错**模式：

1. **无需入站端口、兼容公网 HTTPS 与 Tailscale/EasyTier**：算力节点主动出站连接服务器（公网 HTTPS 或 Tailscale 内网地址），以 `Authorization: Bearer <DIRMAP_WORKER_TOKEN>` 认证（恒定时间校验；服务器未配置该环境变量时全部 worker 接口返回 503）。
2. **智能调度与自动本地回退**：
   - 有兼容且空闲的远端节点在线时，服务器本地 worker 礼让短暂窗口（`DIRMAP_REMOTE_GRACE_SEC`，默认 2.0 秒）由远端强算力节点抢占任务（支持 `process`、`terrain`、`anchors`、`place`、`plan`、`auto_teams`、`choose_teams`、`refine_plan`、`confirm_plan`）。
   - 若无远端节点在线、或远端节点满载、或远端节点断网/合盖导致 45 秒租约超时，服务器会自动回收任务并由其他节点或服务器本机无缝接手，**绝不卡死任务**。
3. **SHA-256 内容寻址缓存与子进程隔离**：
   - 节点按 SHA-256 缓存原图、OSM 参照与高程模型，仅拉取本地缺失的文件，并跨任务复用本地编译好的 C++ 最短路库与通行图缓存（后续规划回传通常仅 ~150 KiB）。
   - 每个任务在独立临时数据目录的子进程中运行，结束后操作系统立即回收全部大数组内存，支持 `--concurrency N` 多图并行处理。
4. **原子提交与安全校验**：
   - 文件下载严格限定于该任务清单中的授权键，禁止任意路径读取。
   - 回传归档校验大小上限（128 MiB）、拒绝符号链接与路径穿越，在服务器 `store.LOCK` 下核对 `editing_stamp` 后通过 `store.stage_artifacts` + `store.save_state` 原子发布。

### 3.2 启动算力节点

1. **服务器端**：在 `/opt/dirmap/config.env`（权限 600）添加一行 `DIRMAP_WORKER_TOKEN=<随机长密钥>` 并重启 `dirmap.service`（如需通过公网 nginx 上传超大拼版图产物，可将 nginx 中 `/api/cluster/worker/` 的 `client_max_body_size` 放宽至 `128m`；若将服务器接入同一 Tailscale 网络，节点也可直连 Tailscale 内网地址绕过公网延迟）。
2. **Linux / macOS 算力节点**：
   ```bash
   source tools/runtime-env.sh   # 或使用已安装 requirements.lock 的 venv
   python3 -B tools/compute_worker.py \
     --server https://85.211.195.104 \
     --token "$DIRMAP_WORKER_TOKEN" \
     --name "MacBook-Air-M4" \
     --concurrency 2 \
     --insecure
   ```
   教师端工作台顶部将自动显示在线算力节点数量与总核心数，任务进度条也会标注当前执行节点。
