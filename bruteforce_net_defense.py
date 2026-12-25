
import ctypes as C
import hashlib
import hmac
import secrets
import time
import queue
import threading

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

# ==========================================
# CONFIGURATION
# ==========================================

ADAPTER_NAME = "SPARP-Lab"
TUNNEL_TYPE = "SPARP"

NODES = 4
STAGES = 3
DIFFICULTY = 2
MAX_ATTEMPTS = 512

RING_CAPACITY = 0x400000
QUEUE_CAPACITY = 32
MAX_PACKET_SIZE = 1500
MAX_PACKETS_PER_SECOND = 10

DLL_PATH = Path(__file__).parent / "wintun.dll"

HANDLE = C.c_void_p
DWORD = C.c_uint32
BYTE_PTR = C.POINTER(C.c_ubyte)

# ==========================================
# WINTUN INTERFACE
# ==========================================

class Wintun:

    def __init__(self):

        self.adapter = None
        self.session = None

        self.dll = C.WinDLL(
            str(DLL_PATH.resolve()),
            use_last_error=True
        )

        self.bind(
            "WintunCreateAdapter",
            [C.c_wchar_p, C.c_wchar_p, C.c_void_p],
            HANDLE
        )

        self.bind(
            "WintunStartSession",
            [HANDLE, DWORD],
            HANDLE
        )

        self.bind(
            "WintunReceivePacket",
            [HANDLE, C.POINTER(DWORD)],
            BYTE_PTR
        )

        self.bind(
            "WintunReleaseReceivePacket",
            [HANDLE, BYTE_PTR],
            None
        )

        self.bind(
            "WintunEndSession",
            [HANDLE],
            None
        )

        self.bind(
            "WintunCloseAdapter",
            [HANDLE],
            None
        )

    def bind(self, name, args, result):

        function = getattr(self.dll, name)
        function.argtypes = args
        function.restype = result

    def start(self):

        self.adapter = self.dll.WintunCreateAdapter(
            ADAPTER_NAME,
            TUNNEL_TYPE,
            None
        )

        if not self.adapter:
            raise C.WinError(C.get_last_error())

        self.session = self.dll.WintunStartSession(
            self.adapter,
            RING_CAPACITY
        )

        if not self.session:
            raise C.WinError(C.get_last_error())

    def receive(self):

        size = DWORD()

        pointer = self.dll.WintunReceivePacket(
            self.session,
            C.byref(size)
        )

        if not pointer:

            error = C.get_last_error()

            if error == 259:
                return None

            raise C.WinError(error)

        try:

            if size.value > MAX_PACKET_SIZE:
                return b""

            return C.string_at(pointer, size.value)

        finally:

            self.dll.WintunReleaseReceivePacket(
                self.session,
                pointer
            )

    def close(self):

        if self.session:

            self.dll.WintunEndSession(self.session)
            self.session = None

        if self.adapter:

            self.dll.WintunCloseAdapter(self.adapter)
            self.adapter = None


# ==========================================
# PARALLEL INWARD PROOF
# ==========================================

def proof_base(packet_id, payload, stage, node):

    return (
        packet_id
        + payload
        + stage.to_bytes(4, "big")
        + node.to_bytes(4, "big")
    )


def inward_proof(packet_id, payload, stage, node):

    base = proof_base(
        packet_id, payload, stage, node
    )

    target = "0" * DIFFICULTY

    for nonce in range(MAX_ATTEMPTS):

        digest = hashlib.sha256(
            base + nonce.to_bytes(4, "big")
        ).hexdigest()

        if digest.startswith(target):

            return stage, node, nonce, digest

    return None


def verify_proof(packet_id, payload, proof):

    stage, node, nonce, digest = proof

    if not 0 <= nonce < MAX_ATTEMPTS:
        return False

    base = proof_base(
        packet_id, payload, stage, node
    )

    expected = hashlib.sha256(
        base + nonce.to_bytes(4, "big")
    ).hexdigest()

    return (
        hmac.compare_digest(expected, digest)
        and expected.startswith("0" * DIFFICULTY)
    )


# ==========================================
# SINGLE AUTHENTICATION GATEWAY
# ==========================================

class Gateway:

    def __init__(self):

        self.__key = secrets.token_bytes(32)

    def authenticate(self, packet_id, payload, proofs):

        if not proofs:
            return None

        if not all(
            verify_proof(packet_id, payload, p)
            for p in proofs
        ):
            return None

        completed = {p[0] for p in proofs}

        if completed != set(range(STAGES)):
            return None

        message = (
            packet_id
            + payload
            + repr(proofs).encode()
        )

        return hmac.new(
            self.__key,
            message,
            hashlib.sha256
        ).hexdigest()


# ==========================================
# VIRTUAL ROUTING ENGINE
# ==========================================

class RoutingEngine:

    def __init__(self):

        self.pending = queue.Queue(QUEUE_CAPACITY)
        self.gateway = Gateway()

        self.running = threading.Event()
        self.running.set()

        self.received = 0
        self.accepted = 0
        self.rejected = 0
        self.proofs = 0

    def submit(self, payload):

        self.received += 1

        if not payload:

            self.rejected += 1
            return

        try:

            self.pending.put_nowait(
                (secrets.token_bytes(16), payload)
            )

        except queue.Full:

            self.rejected += 1

    def process(self, pool, packet_id, payload):

        proofs = []

        for stage in range(STAGES):

            futures = [
                pool.submit(
                    inward_proof,
                    packet_id,
                    payload,
                    stage,
                    node
                )
                for node in range(NODES)
            ]

            accepted = []

            for future in futures:

                result = future.result()

                if result and verify_proof(
                    packet_id, payload, result
                ):
                    accepted.append(result)

            if not accepted:
                return None

            proofs.extend(accepted)

        signature = self.gateway.authenticate(
            packet_id,
            payload,
            proofs
        )

        if signature is None:
            return None

        self.proofs += len(proofs)

        return signature

    def run(self):

        with ThreadPoolExecutor(
            max_workers=NODES
        ) as pool:

            while self.running.is_set():

                try:

                    packet_id, payload = self.pending.get(
                        timeout=0.1
                    )

                except queue.Empty:
                    continue

                try:

                    signature = self.process(
                        pool,
                        packet_id,
                        payload
                    )

                    if signature:

                        self.accepted += 1

                        print(
                            f"AUTH "
                            f"bytes={len(payload)} "
                            f"id={packet_id.hex()[:12]} "
                            f"hmac={signature[:24]}"
                        )

                    else:

                        self.rejected += 1

                finally:

                    self.pending.task_done()

    def stop(self):

        self.running.clear()


# ==========================================
# MAIN LIVE DRIVER
# ==========================================

def main():

    if not DLL_PATH.exists():

        raise FileNotFoundError(
            f"Missing Wintun DLL: {DLL_PATH}"
        )

    driver = Wintun()
    engine = RoutingEngine()
    worker = None

    try:

        driver.start()

        worker = threading.Thread(
            target=engine.run,
            daemon=True
        )

        worker.start()

        print("=" * 60)
        print("SPARP WINTUN DRIVER")
        print("=" * 60)
        print(f"Adapter: {ADAPTER_NAME}")
        print(f"Parallel nodes: {NODES}")
        print(f"Routing stages: {STAGES}")
        print(f"Difficulty: {DIFFICULTY}")
        print("Mode: isolated verification")
        print("Outward gateway: HMAC-SHA256")
        print("=" * 60)

        start = time.monotonic()
        last_report = start
        next_packet = start

        while True:

            now = time.monotonic()

            if now >= next_packet:

                packet = driver.receive()

                if packet is not None:

                    engine.submit(packet)

                    next_packet = (
                        now + 1 / MAX_PACKETS_PER_SECOND
                    )

            if now - last_report >= 1:

                elapsed = max(now - start, 0.001)

                print(
                    f"RX={engine.received} "
                    f"AUTH={engine.accepted} "
                    f"DROP={engine.rejected} "
                    f"PROOFS={engine.proofs} "
                    f"QUEUE={engine.pending.qsize()} "
                    f"P/s={engine.received / elapsed:.2f}"
                )

                last_report = now

            time.sleep(0.005)

    except KeyboardInterrupt:

        print("\nStopping driver...")

    finally:

        engine.stop()

        if worker:
            worker.join()

        driver.close()

        print("Driver closed")


if __name__ == "__main__":
    main()
