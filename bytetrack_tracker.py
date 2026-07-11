"""
ByteTrack Tracker — Kamikaze İHA Takip Sistemi
===============================================

Çalışma mantığı:
  SEARCH modu: Sadece Yüksek Güvenli (High-Conf > 0.30) tespitlerle hedefe kilitlenir.
  TRACK modu (ByteTrack 2-Aşama): 
      Aşama 1: Hedefin tahmin edilen konumuna yakın Yüksek Güvenli bir tespit aranır.
      Aşama 2: Bulunamazsa, Düşük Güvenli (0.10 < conf < 0.30) tespitler aranır. 
               Böylece hedef bulanıklaşsa bile takip kopmaz.

Kullanım:
    python bytetrack_tracker.py
"""

import cv2
import time
from pathlib import Path
import numpy as np
# pyrefly: ignore [missing-import]
from ultralytics import YOLO
import sys

class SimpleBoxTracker:
    """Kalman filtresi olmadan basit bir BBox saklayıcısı (ByteTrack eşleşmesi için)"""
    def __init__(self, bbox_xyxy):
        self.bbox = bbox_xyxy
        self.time_since_update = 0

    def predict(self):
        self.time_since_update += 1
        return self.bbox

    def update(self, bbox_xyxy):
        self.bbox = bbox_xyxy
        self.time_since_update = 0

    def get_bbox(self):
        return self.bbox

    def get_confidence(self):
        if self.time_since_update == 0:
            return 1.0
        return max(0.0, 0.96 ** self.time_since_update)


# ── Ayarlar ───────────────────────────────────────────────────────────────
MODEL_PATH = Path(r"C:\Users\ZEKİ\Desktop\bytetracker\runs\detect\best (1).pt")

if len(sys.argv) > 1:
    VIDEO_PATH = Path(sys.argv[1])
else:
    VIDEO_PATH = Path("video/kamikaze.mp4")

# ByteTrack Özel Güven (Confidence) Ayarları
YOLO_CONF = 0.30             # YOLO çok düşük skorlu hedefleri de çıkarsın (Aşama 2 için)
HIGH_CONF_THRESH = 0.30      # İlk kilitlenme ve Aşama 1 için eşik

SEARCH_INTERVAL = 2      # SEARCH modunda kaç karede bir YOLO çalıştır (FPS'i yüksek tutmak için)
DETECT_INTERVAL = 3      # TRACK modunda kaç karede bir YOLO çalıştır
MATCH_DIST_THRESH = 100.0     # Eşleştirme için max piksel mesafesi
MAX_MISSED_DETECTIONS = 30    # Kaç YOLO döngüsü hedefi bulamazsa SEARCH'e dön
YOLO.imgsz= 640 

def bbox_center(bbox):
    """[x1,y1,x2,y2] → (cx, cy)"""
    return (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0


def match_detection_bytetrack(results, predicted_bbox, max_dist):
    """ByteTrack mantığıyla 2 aşamalı eşleştirme."""
    if len(results[0].boxes) == 0:
        return None, 0.0

    boxes = results[0].boxes.xyxy.cpu().numpy()
    confs = results[0].boxes.conf.cpu().numpy()

    pred_cx, pred_cy = bbox_center(predicted_bbox)

    # Tespitleri ikiye ayır
    high_confs_idx = np.where(confs >= HIGH_CONF_THRESH)[0]
    low_confs_idx = np.where((confs < HIGH_CONF_THRESH) & (confs >= YOLO_CONF))[0]

    def find_closest(indices):
        best_dist = float('inf')
        best_idx = -1
        for i in indices:
            det_cx, det_cy = bbox_center(boxes[i])
            dist = np.sqrt((pred_cx - det_cx) ** 2 + (pred_cy - det_cy) ** 2)
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        
        if best_idx >= 0 and best_dist <= max_dist:
            return boxes[best_idx], float(confs[best_idx]), True
        return None, 0.0, False

    # 1. Aşama: Yüksek Güvenli Tespitlerle Eşleştirme
    box, conf, matched = find_closest(high_confs_idx)
    if matched:
        return box, conf

    # 2. Aşama: Bulunamazsa Düşük Güvenli Tespitlerle Eşleştirme (Kopmayı engeller)
    box, conf, matched = find_closest(low_confs_idx)
    if matched:
        return box, conf

    return None, 0.0


def main():
    if not MODEL_PATH.exists():
        print(f"Hata: Model bulunamadı: {MODEL_PATH}")
        return
    if not VIDEO_PATH.exists():
        print(f"Hata: Video bulunamadı: {VIDEO_PATH}")
        return

    model = YOLO(str(MODEL_PATH))
    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        print("Hata: Video açılamadı.")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("\n--- BYTETRACK TRACKER (2-Aşamalı Eşleştirme) ---\n")

    cv2.namedWindow("ByteTrack Tracker", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    STATE = "SEARCH"
    tracker = None
    missed_detections = 0
    frame_count = 0
    prev_time = time.time()
    lock_start_time = None
    ignored_trackers = []
    show_success_text = False
    last_yolo_conf = 0.0
    next_id = 1
    active_id = None
    last_all_boxes = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        img_h, img_w = frame.shape[:2]
        draw_bbox = None

        av_x1 = int(img_w * 0.25)
        av_y1 = int(img_h * 0.10)
        av_x2 = int(img_w * 0.75)
        av_y2 = int(img_h * 0.90)

        run_yolo = (STATE == "SEARCH" and frame_count % SEARCH_INTERVAL == 0) or \
                   (STATE == "TRACK" and frame_count % DETECT_INTERVAL == 0)
                   
        if run_yolo:
            results = model.predict(frame, conf=YOLO_CONF, verbose=False)
            if len(results[0].boxes) > 0:
                last_all_boxes = results[0].boxes.xyxy.cpu().numpy()
            else:
                last_all_boxes = []
        else:
            results = None

        # Ignored hedefleri güncelle (Arka planda da ByteTrack eşleştirmesi kullanılır)
        active_ignored = []
        ignored_boxes_to_exclude = []
        ignored_boxes_to_draw = []
        for ign in ignored_trackers:
            ign_t = ign['tracker']
            ign_pred = ign_t.predict()
            
            if results is not None:
                matched_box, matched_conf = match_detection_bytetrack(results, ign_pred, MATCH_DIST_THRESH)
                if matched_box is not None:
                    ign_t.update(matched_box)
                    ign['missed'] = 0
                else:
                    ign['missed'] += 1
                    
            if ign['missed'] < MAX_MISSED_DETECTIONS:
                active_ignored.append(ign)
                ign_bbox = ign_t.get_bbox()
                ignored_boxes_to_exclude.append(ign_bbox)
                ignored_boxes_to_draw.append({'bbox': ign_bbox, 'id': ign.get('id', '?')})
                
        ignored_trackers = active_ignored

        # ==============================================================
        #  SEARCH MODU: Her karede YOLO çalıştır, hedef ara
        # ==============================================================
        if STATE == "SEARCH" and results is not None:
            best_conf_inside = -1.0
            best_box_inside = None
            best_conf_outside = -1.0
            best_box_outside = None

            if len(results[0].boxes) > 0:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()
                
                for i, box in enumerate(boxes):
                    if confs[i] < HIGH_CONF_THRESH:
                        continue # ByteTrack: Sadece yüksek skorlularla başlat
                        
                    bcx, bcy = bbox_center(box)
                    is_ignored = False
                    for ign_box in ignored_boxes_to_exclude:
                        icx, icy = bbox_center(ign_box)
                        dist = np.sqrt((bcx - icx)**2 + (bcy - icy)**2)
                        if dist < MATCH_DIST_THRESH:
                            is_ignored = True
                            break
                    
                    if not is_ignored:
                        bx1, by1, bx2, by2 = box
                        is_inside_av = (bx1 >= av_x1) and (bx2 <= av_x2) and (by1 >= av_y1) and (by2 <= av_y2)
                        
                        if is_inside_av:
                            if confs[i] > best_conf_inside:
                                best_conf_inside = float(confs[i])
                                best_box_inside = box
                        else:
                            if confs[i] > best_conf_outside:
                                best_conf_outside = float(confs[i])
                                best_box_outside = box

            # Öncelik: Sarı kare içi
            best_box = None
            best_conf = -1.0
            if best_box_inside is not None:
                best_box = best_box_inside
                best_conf = best_conf_inside
            elif best_box_outside is not None:
                best_box = best_box_outside
                best_conf = best_conf_outside

            if best_box is not None:
                tracker = SimpleBoxTracker(best_box)
                STATE = "TRACK"
                missed_detections = 0
                draw_bbox = best_box
                last_yolo_conf = best_conf
                active_id = next_id
                next_id += 1
                print(f"[Kare {frame_count:04d}] HEDEF BULUNDU → TRACK moduna geçildi (conf: {best_conf:.2f}, ID: {active_id})")

        # ==============================================================
        #  TRACK MODU: Kalman tahmin + aralıklı YOLO düzeltme
        # ==============================================================
        elif STATE == "TRACK":
            predicted = tracker.predict()
            draw_bbox = predicted

            if results is not None:
                matched_box, matched_conf = match_detection_bytetrack(
                    results, predicted, MATCH_DIST_THRESH
                )

                if matched_box is not None:
                    tracker.update(matched_box)
                    draw_bbox = tracker.get_bbox()
                    last_yolo_conf = matched_conf
                    missed_detections = 0
                else:
                    missed_detections += 1

            if missed_detections >= MAX_MISSED_DETECTIONS or tracker.get_confidence() < 0.50:
                STATE = "SEARCH"
                tracker = None
                missed_detections = 0
                draw_bbox = None
                lock_start_time = None
                print(f"[Kare {frame_count:04d}] KİLİT ZAYIFLADI (<%50) → SEARCH moduna geçildi (Eski ID: {active_id})")
                active_id = None

        # ==============================================================
        #  ÇİZİM
        # ==============================================================
        win_w, win_h = img_w, img_h
        try:
            rect = cv2.getWindowImageRect("ByteTrack Tracker")
            if rect[2] > 0 and rect[3] > 0:
                win_w, win_h = rect[2], rect[3]
        except:
            pass

        if win_w != img_w or win_h != img_h:
            frame = cv2.resize(frame, (win_w, win_h))
            
        scale_x = win_w / img_w
        scale_y = win_h / img_h

        # Ignored boxes çizimi
        for ign_info in ignored_boxes_to_draw:
            if isinstance(ign_info, dict):
                ign_bbox = ign_info['bbox']
                ign_id = ign_info['id']
            else:
                ign_bbox = ign_info
                ign_id = "?"

            ix1, iy1, ix2, iy2 = map(int, ign_bbox)
            icx = (ix1 + ix2) / 2.0
            icy = (iy1 + iy2) / 2.0
            iw = ix2 - ix1
            ih = iy2 - iy1

            ix1 = max(0, min(int(icx - iw / 2.0), img_w - 1))
            iy1 = max(0, min(int(icy - ih / 2.0), img_h - 1))
            ix2 = max(0, min(int(icx + iw / 2.0), img_w - 1))
            iy2 = max(0, min(int(icy + ih / 2.0), img_h - 1))

            s_ix1, s_iy1 = int(ix1 * scale_x), int(iy1 * scale_y)
            s_ix2, s_iy2 = int(ix2 * scale_x), int(iy2 * scale_y)
            s_icx, s_icy = int(icx * scale_x), int(icy * scale_y)

            color = (0, 165, 255) # Turuncu
            cv2.rectangle(frame, (s_ix1, s_iy1), (s_ix2, s_iy2), color, 2)
            cv2.putText(frame, f"Ayni Siha ID:{ign_id}", (s_ix1, max(20, s_iy1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            cv2.putText(frame, "HH", (s_icx - 10, s_icy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        cv2.putText(frame, "AK:", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        s_av_x1, s_av_y1 = int(av_x1 * scale_x), int(av_y1 * scale_y)
        s_av_x2, s_av_y2 = int(av_x2 * scale_x), int(av_y2 * scale_y)

        cv2.rectangle(frame, (s_av_x1, s_av_y1), (s_av_x2, s_av_y2), (0, 255, 255), 2)
        cv2.putText(frame, "AV:", (s_av_x1, s_av_y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

        # Diğer tüm tespitleri çiz
        for box in last_all_boxes:
            bcx, bcy = bbox_center(box)
            is_tracked_or_ignored = False
            
            if draw_bbox is not None:
                tcx, tcy = bbox_center(draw_bbox)
                if np.sqrt((bcx - tcx)**2 + (bcy - tcy)**2) < MATCH_DIST_THRESH:
                    is_tracked_or_ignored = True
            
            if not is_tracked_or_ignored:
                for ign_box in ignored_boxes_to_exclude:
                    icx, icy = bbox_center(ign_box)
                    if np.sqrt((bcx - icx)**2 + (bcy - icy)**2) < MATCH_DIST_THRESH:
                        is_tracked_or_ignored = True
                        break

            if not is_tracked_or_ignored:
                bx1, by1, bx2, by2 = box
                s_bx1, s_by1 = int(bx1 * scale_x), int(by1 * scale_y)
                s_bx2, s_by2 = int(bx2 * scale_x), int(by2 * scale_y)
                
                s_bx1 = max(0, min(s_bx1, win_w - 1))
                s_by1 = max(0, min(s_by1, win_h - 1))
                s_bx2 = max(0, min(s_bx2, win_w - 1))
                s_by2 = max(0, min(s_by2, win_h - 1))

                cv2.rectangle(frame, (s_bx1, s_by1), (s_bx2, s_by2), (255, 0, 0), 2) # Mavi kutu
                cv2.putText(frame, "Tespit", (s_bx1, max(20, s_by1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

        if draw_bbox is not None and STATE == "TRACK":
            x1, y1, x2, y2 = draw_bbox
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            w = x2 - x1
            h = y2 - y1

            x1 = cx - w / 2.0
            y1 = cy - h / 2.0
            x2 = cx + w / 2.0
            y2 = cy + h / 2.0

            x1 = max(0, min(int(x1), img_w - 1))
            y1 = max(0, min(int(y1), img_h - 1))
            x2 = max(0, min(int(x2), img_w - 1))
            y2 = max(0, min(int(y2), img_h - 1))

            s_x1, s_y1 = int(x1 * scale_x), int(y1 * scale_y)
            s_x2, s_y2 = int(x2 * scale_x), int(y2 * scale_y)
            s_cx, s_cy = int(cx * scale_x), int(cy * scale_y)

            conf = tracker.get_confidence()
            
            min_req_w = img_w * 0.05
            min_req_h = img_h * 0.05
            is_large_enough = (w >= min_req_w) or (h >= min_req_h)
            
            is_inside_av = (x1 >= av_x1) and (x2 <= av_x2) and (y1 >= av_y1) and (y2 <= av_y2)
            
            if conf > 0.5 and is_inside_av and is_large_enough:
                color = (0, 0, 255)       
                text_ah = f"AH: (Gecerli: {conf:.2f}) ID:{active_id}"
                if lock_start_time is None:
                    lock_start_time = time.time()
                    show_success_text = False

            else:
                color = (0, 165, 255)     
                text_ah = f"AH: (Gecersiz: {conf:.2f}) ID:{active_id}"
                lock_start_time = None

            cv2.rectangle(frame, (s_x1, s_y1), (s_x2, s_y2), color, 2)
            cv2.putText(frame, text_ah, (s_x1, s_y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            cv2.putText(frame, f"YOLO Conf: {last_yolo_conf:.2f}", (s_x1, s_y2 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            cv2.putText(frame, "HH", (s_cx - 10, s_cy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        else:
            lock_start_time = None

        if lock_start_time is not None:
            elapsed = time.time() - lock_start_time
            if elapsed >= 4.0:
                snap_name = f"kilit_siha_{frame_count}.jpg"
                cv2.imwrite(snap_name, frame)
                print(f"[BİLGİ] 4 saniye kilitlenildi. Görüntü kaydedildi: {snap_name}")
                
                ignored_trackers.append({'tracker': tracker, 'missed': 0, 'id': active_id})
                STATE = "SEARCH"
                tracker = None
                draw_bbox = None
                lock_start_time = None
                show_success_text = True
            else:
                counter_text = f"{elapsed:.1f} sn"
                text_color = (0, 0, 255)
                cv2.putText(frame, counter_text, (s_av_x2 - 180, s_av_y1 + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 1)
                            
        if show_success_text:
            cv2.putText(frame, "Kilitlenme Basarili!", (s_av_x2 - 250, s_av_y1 + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 1)

        # FPS ve durum
        now = time.time()
        fps = 1.0 / (now - prev_time + 1e-6)
        prev_time = now

        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"STATE: {STATE}", (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if STATE == "TRACK" else (0, 0, 255), 2)

        if frame_count % 50 == 0:
            print(f"[Kare {frame_count:04d}/{total_frames}] {STATE} | FPS: {fps:.1f} | Miss: {missed_detections}")

        cv2.imshow("ByteTrack Tracker", frame)
        if cv2.waitKey(1) & 0xFF in (27, ord('q')):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nToplam {frame_count} kare işlendi.")


if __name__ == "__main__":
    main()


