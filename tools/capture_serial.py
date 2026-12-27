"""抓取设备串口日志到文件，供排查上下行音频问题使用。

用法：
    python capture_serial.py                       # 默认 COM10，写到 %TEMP%\device_serial.log
    python capture_serial.py --port COM4 --out d:\logs\dev.log

设备侧关注这几行：
    Application: 下行解码队列满，丢弃 N 帧（播放会有爆音/少字）
    Application: 音频上报持续阻塞（1 秒丢弃 N 帧），断开连接回到待机
    Application: STATE: ...
"""

from __future__ import annotations

import argparse
import os
import time

import serial


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM10")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--out", default=os.path.join(os.environ["TEMP"], "device_serial.log"))
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    # USB-Serial/JTAG 打开时不要拉 DTR/RTS，否则会把设备复位
    ser = serial.Serial(args.port, args.baud, timeout=0.2, dsrdtr=False, rtscts=False)
    ser.dtr = False
    ser.rts = False
    with open(args.out, "w", encoding="utf-8", buffering=1) as fp:
        fp.write(f"=== capture {time.strftime('%H:%M:%S')} on {args.port} ===\n")
        while True:
            try:
                data = ser.readline()
            except Exception as exc:  # 端口被占用或设备被拔掉
                fp.write(f"=== capture aborted: {exc} ===\n")
                break
            if not data:
                continue
            fp.write(data.decode("utf-8", "replace").rstrip() + "\n")


if __name__ == "__main__":
    main()
