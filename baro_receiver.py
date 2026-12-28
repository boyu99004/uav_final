import socket
import json
import threading
import time
import config

class BaroReceiver:
    def __init__(self, port=config.BARO_UDP_PORT):
        self.port = port
        self.running = False
        self.pressure = None
        self.temperature = None
        self.rel_altitude_m = 0.0
        self.lock = threading.Lock()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.settimeout(1.0)

    def start(self):
        self.sock.bind(("0.0.0.0", self.port))
        self.running = True
        self.thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.thread.start()

    def _listen_loop(self):
        while self.running:
            try:
                data, _ = self.sock.recvfrom(1024)
                payload = json.loads(data.decode("utf-8"))
                with self.lock:
                    self.pressure = payload.get("p")
                    self.temperature = payload.get("t")
                    self.rel_altitude_m = payload.get("alt", 0.0)
            except (socket.timeout, json.JSONDecodeError, UnicodeDecodeError):
                continue
            except OSError:
                break

    def get_latest(self):
        with self.lock:
            return self.pressure, self.temperature, self.rel_altitude_m

    def stop(self):
        self.running = False
        try:
            self.sock.close()
        except OSError:
            pass


if __name__ == "__main__":
    receiver = BaroReceiver()
    receiver.start()
    print(f"開始監聽氣壓計 UDP Port {receiver.port} ... (按 Ctrl+C 停止)")
    try:
        while True:
            p, t, alt = receiver.get_latest()
            if p is not None:
                print(f"氣壓: {p:.2f} hPa | 溫度: {t:.1f} °C | 相對高度: {alt:.3f} m")
            else:
                print("等待 ESP32 氣壓計資料中...")
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n停止接收氣壓計資料。")
    finally:
        receiver.stop()