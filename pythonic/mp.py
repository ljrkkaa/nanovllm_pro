import multiprocessing as mp
import multiprocessing as mp
import time
import os
import signal


def worker(rank, stop_event):
    """
    子进程执行函数。

    参数:
    - rank: 进程编号（便于打印和区分）
    - stop_event: 父进程传入的 Event，用于通知子进程退出循环

    行为：打印启动信息，进入循环，每秒打印一次运行状态；当 stop_event 被设置时退出循环并打印退出信息。
    """
    # 打印 PID 帮助在多进程环境中追踪输出来源
    print(f"[PID {os.getpid()}] worker {rank} started")

    # 循环直到收到父进程的退出信号（通过 Event.set()）
    while not stop_event.is_set():
        time.sleep(1)
        print(f"[PID {os.getpid()}] worker {rank} running")

    # 收到退出通知后的清理/退出点（此处仅打印）
    print(f"[PID {os.getpid()}] worker {rank} exiting")


class ProcessManager:
    """
    进程管理器：负责创建、启动、通知停止以及统一回收子进程。

    设计要点：
    - 使用 mp.get_context('spawn') 明确上下文，避免在某些平台或复杂依赖下 fork 导致的问题。
    - 为每个子进程创建一个独立的 Event，父进程通过设置该 Event 来通知对应子进程退出。
    - 保存 Process 和 Event 的列表，便于统一管理（stop / join / terminate）。
    """

    def __init__(self, num_workers):
        self.num_workers = num_workers
        # 保存 Process 实例，用于 later join/terminate
        self.ps = []
        # 保存对应的 Event，用于父进程通知子进程退出
        self.events = []

        # 多进程上下文：使用 spawn 启动模式以提高兼容性（尤其是在 macOS/Windows 或需要安全导入时）
        self.ctx = mp.get_context("spawn")

    def start(self):
        """创建并启动所有子进程，同时保存进程对象和事件。"""
        for i in range(self.num_workers):
            # 每个子进程对应一个 Event 用于父->子通知
            ev = self.ctx.Event()
            # 使用上下文创建 Process，确保与 ctx 一致
            p = self.ctx.Process(target=worker, args=(i, ev))
            p.start()

            # 保存以便后续控制（stop / join）
            self.ps.append(p)
            self.events.append(ev)

    def stop(self):
        """通过设置所有 Event 来通知子进程退出（非强制终止）。"""
        for ev in self.events:
            ev.set()

    def join(self):
        """等待所有子进程退出并回收。"""
        for p in self.ps:
            p.join()


if __name__ == "__main__":
    # 示例：启动 4 个 worker，运行 3 秒后发出停止信号并等待退出
    mgr = ProcessManager(num_workers=4)
    mgr.start()

    time.sleep(3)

    mgr.stop()
    mgr.join()
