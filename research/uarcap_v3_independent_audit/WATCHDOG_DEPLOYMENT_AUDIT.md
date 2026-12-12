# 从工作进程到 GitHub 的失效路径

依据 028e8bc src/uarcap_qfes、scripts、configs 及 1df47f0 恢复分支。没有接触生产主机。当前判断为暂缓上线。运行状态只能说明指定采集时点。13:16:11 北京时间的 bfc14430d7ed64fad747941b99d510ce9a00519d 仍为 85 项完成、F4 k5 运行、PID 2210664，SERVER_RUNTIME_STATUS.json 字符串为 98%，数值字段为 100%，可能不同采样。public_artifacts 相比 128c4ed 仅索引变动，预测、指标、回执树未变。

## 恢复判定

* watchdog_recovery.py:26–35,125–135 校验标记和三个精确 SHA，未发现通配。但 7dbc… 运行本地版、ff20… tokenizer 版及 fc1a… 新工程版语义有差异，混用会让旧版在新部署验收中仍通过。同目录其他模块、Python 路径和常驻进程不在证明范围。DELIVERY_CHECK.json 实调 verifier，1df47f0 单独作为安装树报 fix_marker_missing，ac3bd52、028e8bc 及候选通过。重试有 60/300/900/1800 秒等待，第五次升格。状态文件异常会复位，不能视为不可突破的总上限。
* scripts/run_task_worker.sh:22–43 用项目 flock 限制单调度器。watchdog_recovery.py:147–205 查 /proc 并试锁后立即释放，之后另有进程可获取。:239–260 只验 pid 活、epoch 增长。CPU 注入活 PID 123、心跳 PID 456 返回成功。候选补丁增加 PID 一致性，仍需真实启动时间、用户、命令行、工作根、task_id 和服务实例核对，防止 PID 复用。
* watchdog.py:156–257 解决部分长预处理误判，首次采基线、有 CPU 进展就等。只看父进程 ticks，子进程计算、磁盘等待、模型冷启动可能没有父进程推进，忙循环会伪装成活跃。等待锁与零估时任务长时间豁免。GPU 活跃也未必属于本进程。应将“卡住”与“不确定”分开，证据不足只告警。未证实当前运行有误杀。

## 资源互斥

server_runner.py:102–147,404–431 在任务级持锁并写等待心跳。CUDA_PREP_TASK_TYPES 覆盖四类，另靠 est_gpu_hours > 0。冻结 DAG 中八个 eval_2990 原为零估时，历史计划允许复用。实测 128c4ed 的八项均改为 1.375，已消除该触发条件（DAG_CROSSCHECK.json）。仅保留未来恢复旧配置的防回归风险。准备任务按查询间隔写心跳，不能表示单条内部持续进展。独立特征提取不受该调度器保护。

P9 父调度器在锁内调用 eval_adapter.py:1571–1578 的独立子进程。历史 Qwen:54,327–338 和 Mistral:346–357 又获取 /home/bn/videoufo_research/gpu.lock。uarcap_q2/common/gpu_lock.py:70,105–155 的重入是进程内的，独立打开再 LOCK_NB 可能直接报忙，另有 idle 检查。静态确认同路径的二次获取，未在真实部署重现，不断言永久死锁。必须选定唯一持锁者，禁止简单删锁或看到 GPU 空闲就启动。

## 交付与过时状态

* M4 旧实现被 fixed_mean_token_matched_ctrl 路径触发。1df47f0 的豁免在 028e8bc milestone_delivery.py:45,76–80 仍按子串匹配，反例附加另一 token 目录仍通过。候选仅豁免三个冻结库下两种汇总 JSON 路径。仅文件名审核不足以证明内容安全。
* :149–175 的 add 有路径限制，commit 使用整个暂存区。tools/delivery_check.py 在无远端、仅允许本地文件协议的临时仓库复现额外提交 unrelated.txt。推送失败能写队列，但 server_runner.py:1047–1058 只依据打包返回值记完成，watchdog.py:178–209 可在仍有待发项时自行归档。没有核到保证最终交付的持久消费者。需要专用干净索引、逐文件清单和远端 commit 核验。状态分支定时更新不能代替里程碑成功。
* 工程候选 4b564d0c0e69208db0b3b612dbd5ff87d89d6224 只改上面两处归属判断和回归测试，父提交 028e8bc。没有修复调度、评分、路径、版本控制和协议问题，不具备整包上线资格。
