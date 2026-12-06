"""
RetroLens (versi Python)
Kamera retro berbasis gestur tangan.

LENSA : bentuk huruf "L" dengan KEDUA tangan (jari lain dikepal) -> muncul bingkai.
        Tahan diam 2.5 detik -> foto otomatis diluruskan (perspective warp),
        diberi filter retro + cap tanggal, lalu disimpan di folder "foto".
GAMBAR: tekan g. Telunjuk = menggambar, peace = pindah tanpa menggambar,
        kepalan (tahan) = hapus, telapak terbuka (tahan) = kembali ke lensa.

Tombol: n/b = filter berikut/sebelumnya, 1-7 = pilih filter, spasi = foto manual,
        g = ganti mode lensa/gambar, c = hapus gambar, s = simpan screenshot, q/Esc = keluar
"""
import math
import os
import time

import cv2
import numpy as np
import mediapipe as mp

# ---------------- PENGATURAN (boleh diubah) ----------------
SUMBER = 0            # 0 = webcam laptop. Untuk HP sebagai kamera: "http://192.168.1.11:8080/video"
MIRROR = True         # True untuk webcam depan (seperti cermin). Ubah False kalau pakai kamera HP belakang
HOLD_SECONDS = 2.5    # lama menahan tangan sebelum foto otomatis
HOLD_MOVE = 28        # toleransi gerakan (piksel) selama menahan
FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "foto")
# ------------------------------------------------------------

AMBER = (0, 170, 255)
mp_hands = mp.solutions.hands


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ===================== FILTER RETRO =====================
BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) + 0.5) / 16.0
CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def to_bgr(gray):
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def f_mono(img):
    return to_bgr(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))


def f_kontras(img):
    g = CLAHE.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    return to_bgr(cv2.convertScaleAbs(g, alpha=1.3, beta=-25))


def f_film(img):
    h, w = img.shape[:2]
    m = np.array([[.131, .534, .272], [.168, .686, .349], [.189, .769, .393]], np.float32)  # sepia (BGR)
    out = cv2.transform(img.astype(np.float32), m)
    out += np.random.normal(0, 9, (h, w, 1)).astype(np.float32)  # butiran film
    yy = np.linspace(-1, 1, h)[:, None]
    xx = np.linspace(-1, 1, w)[None, :]
    vig = np.exp(-(xx ** 2 + yy ** 2) / (2 * 0.7 ** 2)).astype(np.float32)  # vignette
    out *= (0.45 + 0.55 * vig)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def f_garis(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    return to_bgr(cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 6))


def f_ambang(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, t = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return to_bgr(t)


def f_dither(img):
    h, w = img.shape[:2]
    sw, sh = max(8, w // 2), max(8, h // 2)
    g = cv2.cvtColor(cv2.resize(img, (sw, sh)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    g = np.clip((g - 0.5) * 1.3 + 0.5, 0, 1)
    t = np.tile(BAYER4, (sh // 4 + 1, sw // 4 + 1))[:sh, :sw]
    out = ((g > t) * 255).astype(np.uint8)
    out = cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST)
    return to_bgr(out)


def f_negatif(img):
    return cv2.bitwise_not(img)


FILTERS = [("MONO", f_mono), ("KONTRAS", f_kontras), ("FILM", f_film), ("GARIS", f_garis),
           ("AMBANG", f_ambang), ("DITHER", f_dither), ("NEGATIF", f_negatif)]


# ===================== TANGAN & BINGKAI =====================
def finger_states(p):
    size = dist(p[0], p[9]) or 1.0
    return {
        "thumb": dist(p[4], p[5]) > 0.5 * size,
        "index": dist(p[8], p[0]) > dist(p[6], p[0]) * 1.1,
        "middle": dist(p[12], p[0]) > dist(p[10], p[0]) * 1.1,
        "ring": dist(p[16], p[0]) > dist(p[14], p[0]) * 1.1,
        "pinky": dist(p[20], p[0]) > dist(p[18], p[0]) * 1.1,
    }


def corner_and_arms(p):
    """Titik sudut huruf L (pangkal jempol-telunjuk) dan arah dua lengannya."""
    P = np.array([(p[2][0] + p[5][0]) / 2, (p[2][1] + p[5][1]) / 2], np.float32)
    u = np.array(p[8], np.float32) - P   # lengan telunjuk
    v = np.array(p[4], np.float32) - P   # lengan jempol
    return P, u / (np.linalg.norm(u) + 1e-6), v / (np.linalg.norm(v) + 1e-6)


def is_L(p):
    s = finger_states(p)
    if not (s["thumb"] and s["index"]) or s["middle"] or s["ring"] or s["pinky"]:
        return False
    _, u, v = corner_and_arms(p)
    return abs(float(np.dot(u, v))) < 0.6   # kira-kira siku-siku


def order_quad(pts):
    """Urutkan 4 titik: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah."""
    pts = np.array(pts, np.float32)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    i = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -i, axis=0)


def valid_quad(q, w, h):
    if cv2.contourArea(q) < 0.04 * w * h:
        return False
    if not cv2.isContourConvex(q.astype(np.int32)):
        return False
    if q[:, 0].min() < -0.3 * w or q[:, 0].max() > 1.3 * w or q[:, 1].min() < -0.3 * h or q[:, 1].max() > 1.3 * h:
        return False
    return True


def intersect(p, d, q, e):
    A = np.array([[d[0], -e[0]], [d[1], -e[1]]], np.float64)
    if abs(np.linalg.det(A)) < 0.25:   # hampir sejajar
        return None
    t, s = np.linalg.solve(A, np.array([q[0] - p[0], q[1] - p[1]], np.float64))
    return float(t), float(s)


def build_quad(h1, h2, w, h):
    P1, u1, v1 = corner_and_arms(h1)
    P2, u2, v2 = corner_and_arms(h2)
    best, best_area = None, 0.0
    for (a1, a2), (b1, b2) in (((u1, v2), (v1, u2)), ((u1, u2), (v1, v2))):
        r1 = intersect(P1, a1, P2, a2)
        r2 = intersect(P1, b1, P2, b2)
        if r1 is None or r2 is None:
            continue
        if min(r1[0], r1[1], r2[0], r2[1]) < 10:
            continue
        X1 = P1 + a1 * r1[0]
        X2 = P1 + b1 * r2[0]
        q = order_quad([P1, X1, P2, X2])
        if valid_quad(q, w, h):
            area = cv2.contourArea(q)
            if area > best_area:
                best, best_area = q, area
    if best is None:   # cadangan: persegi dari dua sudut
        x1, y1 = P1
        x2, y2 = P2
        q = order_quad([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
        if valid_quad(q, w, h):
            best = q
    return best


# ===================== TAMPILAN =====================
def txt(img, s, org, scale=0.6, color=(255, 255, 255), th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def apply_quad_view(disp, quad, fn):
    """Gelapkan luar bingkai, tampilkan filter di dalam bingkai."""
    h, w = disp.shape[:2]
    out = cv2.convertScaleAbs(disp, alpha=0.45)
    x, y, bw, bh = cv2.boundingRect(quad.astype(np.int32))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
    if x1 - x0 < 40 or y1 - y0 < 40:
        return out
    roi = disp[y0:y1, x0:x1]
    fr = fn(roi)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    m = mask[y0:y1, x0:x1] > 0
    sub = out[y0:y1, x0:x1]
    sub[m] = fr[m]
    return out


def draw_brackets(img, q, color=AMBER):
    cv2.polylines(img, [q.astype(np.int32).reshape(-1, 1, 2)], True, color, 1, cv2.LINE_AA)
    for i in range(4):
        p = q[i]
        for nb in (q[(i + 1) % 4], q[(i - 1) % 4]):
            d = nb - p
            n = float(np.linalg.norm(d)) + 1e-6
            e = p + d / n * min(40.0, n * 0.3)
            cv2.line(img, (int(p[0]), int(p[1])), (int(e[0]), int(e[1])), color, 4, cv2.LINE_AA)


def take_photo(raw, quad, fn):
    h, w = raw.shape[:2]
    pts = quad.copy().astype(np.float32)
    if MIRROR:   # kembalikan ke koordinat kamera asli supaya hasil tidak terbalik
        pts[:, 0] = (w - 1) - pts[:, 0]
        pts = pts[[1, 0, 3, 2]]
    tl, tr, br, bl = pts
    wd = int(max(dist(tl, tr), dist(bl, br)))
    hd = int(max(dist(tl, bl), dist(tr, br)))
    if wd < 40 or hd < 40:
        return None
    k = min(1.0, 1280.0 / max(wd, hd))
    wd, hd = int(wd * k), int(hd * k)
    dst = np.float32([[0, 0], [wd - 1, 0], [wd - 1, hd - 1], [0, hd - 1]])
    M = cv2.getPerspectiveTransform(pts, dst)
    out = fn(cv2.warpPerspective(raw, M, (wd, hd)))

    stamp = time.strftime("'%y %m %d")   # cap tanggal ala kamera jadul
    sc = max(0.6, wd / 900.0)
    (tw, th), _ = cv2.getTextSize(stamp, cv2.FONT_HERSHEY_DUPLEX, sc, 2)
    cv2.putText(out, stamp, (wd - tw - 20, hd - 20), cv2.FONT_HERSHEY_DUPLEX, sc, (0, 120, 255), 2, cv2.LINE_AA)
    out = cv2.copyMakeBorder(out, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=(245, 245, 245))

    os.makedirs(FOLDER, exist_ok=True)
    path = os.path.join(FOLDER, time.strftime("retrolens_%Y%m%d_%H%M%S.jpg"))
    cv2.imwrite(path, out)
    return path, out


def main():
    if isinstance(SUMBER, int):
        cap = cv2.VideoCapture(SUMBER, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(SUMBER)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    else:
        cap = cv2.VideoCapture(SUMBER)
    if not cap.isOpened():
        print("Kamera tidak bisa dibuka. Tutup aplikasi lain yang memakai kamera, atau cek SUMBER.")
        return

    hands = mp_hands.Hands(max_num_hands=2, model_complexity=1,
                           min_detection_confidence=0.6, min_tracking_confidence=0.5)
    win = "RetroLens"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    mode, fi = "LENS", 0
    quad_s, ref, hold_t, cool_until = None, None, 0.0, 0.0
    flash, toast, want_shot = 0.0, None, False
    canvas, last_pt, draw_s, hue = None, None, None, 0
    g_name, g_t = None, 0.0

    while True:
        ok, raw = cap.read()
        if not ok:
            print("Gagal membaca kamera.")
            break
        if raw.shape[1] > 1280:
            s = 1280.0 / raw.shape[1]
            raw = cv2.resize(raw, (1280, int(raw.shape[0] * s)))
        disp = cv2.flip(raw, 1) if MIRROR else raw.copy()
        h, w = disp.shape[:2]
        res = hands.process(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
        hp = [[(l.x * w, l.y * h) for l in hm.landmark] for hm in (res.multi_hand_landmarks or [])]
        now = time.time()
        view = disp

        if mode == "LENS":
            Ls = [p for p in hp if is_L(p)]
            quad = build_quad(Ls[0], Ls[1], w, h) if len(Ls) >= 2 else None

            if quad is not None:
                quad_s = quad if quad_s is None else (quad_s * 0.6 + quad * 0.4)
                held = 0.0
                if now >= cool_until:
                    if ref is None or np.abs(quad_s - ref).max() > HOLD_MOVE:
                        ref, hold_t = quad_s.copy(), now
                    held = now - hold_t
                view = apply_quad_view(disp, quad_s, FILTERS[fi][1])
                draw_brackets(view, quad_s)

                frac = min(held / HOLD_SECONDS, 1.0)
                bw = int(w * 0.4)
                bx, by = (w - bw) // 2, h - 60
                cv2.rectangle(view, (bx, by), (bx + bw, by + 10), (60, 60, 60), -1)
                cv2.rectangle(view, (bx, by), (bx + int(bw * frac), by + 10), AMBER, -1)
                txt(view, "TAHAN DIAM..." if held > 0 else "tunggu sebentar", (bx, by - 10), 0.55, AMBER)
                if held > 0.3:
                    cx, cy = int(quad_s[:, 0].mean()), int(quad_s[:, 1].mean())
                    txt(view, str(int(math.ceil(HOLD_SECONDS - held))), (cx - 15, cy + 15), 1.6, AMBER, 3)

                if held >= HOLD_SECONDS or want_shot:
                    result = take_photo(raw, quad_s, FILTERS[fi][1])
                    if result:
                        path, img = result
                        th_h = 140
                        thumb = cv2.resize(img, (max(1, int(th_h * img.shape[1] / img.shape[0])), th_h))
                        toast = (thumb, now + 3.5)
                        flash = 1.0
                        print("Foto disimpan:", path)
                    ref, cool_until = None, now + 2.5
            else:
                quad_s, ref = None, None
                txt(view, "Bentuk huruf L dengan KEDUA tangan, jari lain dikepal", (12, h - 24), 0.6, AMBER)

            for p in hp:
                col = (0, 255, 120) if is_L(p) else (200, 200, 200)
                for i in (4, 8):
                    cv2.circle(view, (int(p[i][0]), int(p[i][1])), 6, col, -1)
            want_shot = False

        else:  # mode GAMBAR
            if canvas is None or canvas.shape[:2] != (h, w):
                canvas = np.zeros((h, w, 3), np.uint8)
            name = None
            if hp:
                s = finger_states(hp[0])
                if s["index"] and not s["middle"] and not s["ring"] and not s["pinky"]:
                    name = "point"
                elif s["index"] and s["middle"] and not s["ring"] and not s["pinky"]:
                    name = "peace"
                elif not (s["index"] or s["middle"] or s["ring"] or s["pinky"]):
                    name = "fist"
                elif s["index"] and s["middle"] and s["ring"] and s["pinky"]:
                    name = "palm"
            if name != g_name:
                g_name, g_t = name, now
            held = now - g_t

            cursor = None
            if name == "point":
                tip = np.array(hp[0][8], np.float32)
                draw_s = tip if draw_s is None else draw_s * 0.5 + tip * 0.5
                cur = (int(draw_s[0]), int(draw_s[1]))
                hue = (hue + 1) % 180
                color = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
                if last_pt is not None:
                    cv2.line(canvas, last_pt, cur, color, 6, cv2.LINE_AA)
                last_pt, cursor = cur, cur
            else:
                last_pt, draw_s = None, None
                if name == "peace":
                    cursor = (int(hp[0][8][0]), int(hp[0][8][1]))

            if name == "fist" and held > 0.8:
                canvas[:] = 0
                g_name = None
            elif name == "palm" and held > 1.5:
                mode, g_name = "LENS", None
                quad_s, ref, cool_until = None, None, now + 1.5

            base = cv2.convertScaleAbs(disp, alpha=0.6)
            glow = cv2.GaussianBlur(canvas, (0, 0), 8)
            view = cv2.add(cv2.add(base, glow), canvas)
            if cursor:
                cv2.circle(view, cursor, 10, (255, 255, 255), 2, cv2.LINE_AA)
            txt(view, "GAMBAR: telunjuk=gambar | peace=pindah | kepal=hapus | telapak(tahan)=lensa",
                (12, h - 24), 0.55, AMBER)

        # HUD
        txt(view, "RETROLENS  [%s]  filter: %s (n/b)  |  g=mode  spasi=foto  q=keluar"
            % (mode, FILTERS[fi][0]), (12, 28), 0.55, (255, 255, 255))

        if toast and now < toast[1]:
            th_img = toast[0]
            hh, ww = th_img.shape[:2]
            y0, x0 = h - hh - 90, 20
            if y0 > 40 and x0 + ww < w:
                view[y0:y0 + hh, x0:x0 + ww] = th_img
                cv2.rectangle(view, (x0, y0), (x0 + ww, y0 + hh), (255, 255, 255), 2)
                txt(view, "tersimpan di folder 'foto'", (x0, y0 - 8), 0.5, AMBER)

        if flash > 0:
            white = np.full_like(view, 255)
            view = cv2.addWeighted(view, 1 - flash * 0.8, white, flash * 0.8, 0)
            flash -= 0.12

        cv2.imshow(win, view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("n"):
            fi = (fi + 1) % len(FILTERS)
        elif key == ord("b"):
            fi = (fi - 1) % len(FILTERS)
        elif ord("1") <= key <= ord("7"):
            fi = key - ord("1")
        elif key == ord("g"):
            mode = "DRAW" if mode == "LENS" else "LENS"
            quad_s, ref, g_name = None, None, None
        elif key == ord("c") and canvas is not None:
            canvas[:] = 0
        elif key == 32:
            want_shot = True
        elif key == ord("s"):
            os.makedirs(FOLDER, exist_ok=True)
            p = os.path.join(FOLDER, time.strftime("layar_%Y%m%d_%H%M%S.jpg"))
            cv2.imwrite(p, view)
            print("Screenshot disimpan:", p)

    hands.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
