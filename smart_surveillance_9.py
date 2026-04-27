import cv2
from ultralytics import YOLO
import numpy as np
from datetime import datetime
import json
import os
import torch
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel, Blip2Processor, Blip2ForConditionalGeneration
from PIL import Image
from collections import defaultdict
import insightface
from insightface.app import FaceAnalysis
import pickle

class AdvancedSurveillanceSystem:
    def __init__(self, use_blip2=True, use_clip=True, use_insightface=True, device=None):
        """
        Advanced Surveillance with InsightFace + Anomaly Detection
       
        Features:
        - Face recognition with database matching
        - Gender detection (accurate)
        - Anomaly detection (fighting, stealing, running, etc.)
        - Action classification (normal vs suspicious)
        - ByteTrack for consistent ID tracking
        """
        print("\n" + "="*75)
        print("🔒 ADVANCED SURVEILLANCE SYSTEM")
        print("   InsightFace + BLIP-2 + CLIP + Anomaly Detection + ByteTrack")
        print("="*75)
       
        # Device setup
        if device is None:
            if torch.cuda.is_available():
                try:
                    test_tensor = torch.zeros(1).cuda()
                    self.device = "cuda"
                    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
                except RuntimeError:
                    self.device = "cpu"
                    print("✓ Device: CPU (GPU not compatible)")
            else:
                self.device = "cpu"
                print("✓ Device: CPU")
        else:
            self.device = device
            print(f"✓ Device: {device.upper()}")
       
        # Load models
        print("\n📦 Loading AI Models...")
       
        # YOLO for person detection with ByteTrack
        print("  → YOLO + ByteTrack (person detection + tracking)...", end=" ")
        self.yolo_model = YOLO('yolov8n.pt')
        if self.device == "cpu":
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
        print("✓")
       
        # BLIP-2 for scene descriptions
        self.use_blip2 = use_blip2
        if self.use_blip2:
            print("  → BLIP-2 (scene understanding)...", end=" ")
            try:
                self.blip2_processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
                self.blip2_model = Blip2ForConditionalGeneration.from_pretrained(
                    "Salesforce/blip2-opt-2.7b",
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
                ).to(self.device)
                self.blip2_model.eval()
                print("✓")
            except Exception as e:
                print(f"✗ ({e})")
                self.use_blip2 = False
       
        # CLIP for action classification and anomaly detection
        self.use_clip = use_clip
        if self.use_clip:
            print("  → CLIP (clothing + action analysis)...", end=" ")
            try:
                self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(self.device)
                self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
                self.clip_model.eval()
                print("✓")
            except Exception as e:
                print(f"✗ ({e})")
                self.use_clip = False
       
        # InsightFace for face recognition
        self.use_insightface = use_insightface
        if self.use_insightface:
            print("  → InsightFace (face recognition)...", end=" ")
            try:
                self.face_app = FaceAnalysis(providers=['CPUExecutionProvider'])
                self.face_app.prepare(ctx_id=0, det_size=(640, 640))
               
                # Load face database
                self.face_database_path = "face_database.pkl"
                self.load_face_database()
                print("✓")
            except Exception as e:
                print(f"✗ ({e})")
                self.use_insightface = False
       
        # Extended action categories for better detection
        self.normal_actions = [
            "person walking normally",
            "person standing calmly",
            "person sitting down",
            "person talking to someone",
            "person using phone",
            "person reading a book",
            "person working at desk",
            "person shopping",
            "person waiting patiently",
            "person eating food",
            "person drinking beverage",
            "person carrying bags",
            "person looking at phone",
            "person walking with purpose",
            "person browsing items",
            "person in line waiting",
            "person casually walking"
        ]
       
        self.suspicious_actions = [
            "person running very fast",
            "person fighting aggressively",
            "person stealing items",
            "person breaking objects",
            "person in aggressive stance",
            "person attacking someone",
            "person lying unconscious",
            "person holding weapon",
            "person vandalizing property",
            "person throwing objects violently",
            "person pushing someone aggressively"
        ]
       
        # Tracking
        self.tracked_persons = {}
        self.scene_context = {'activity': 'unknown', 'description': 'N/A', 'last_update': 0}
        self.analysis_interval = 3.0
        self.anomaly_history = defaultdict(list)
       
        # Alert system - OPTIMIZED THRESHOLD
        self.alerts = []
        self.alert_threshold = 0.82  # Optimized threshold to minimize false positives
       
        # Logging
        os.makedirs("surveillance_logs", exist_ok=True)
        os.makedirs("alerts", exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_file = f"surveillance_logs/log_{timestamp}.json"
        self.csv_file = f"surveillance_logs/log_{timestamp}.csv"
        self.alert_file = f"alerts/alerts_{timestamp}.json"
        self.activities = []
       
        print("\n" + "="*75)
        print("✅ System Ready!")
        print(f"📁 Face Database: {len(self.face_database)} faces loaded" if self.use_insightface else "⚠️  No face database")
        print(f"🎯 Anomaly Threshold: {self.alert_threshold} (Higher = Less false positives)")
        print("="*75 + "\n")
   
    def load_face_database(self):
        """Load face database from file"""
        if os.path.exists(self.face_database_path):
            with open(self.face_database_path, 'rb') as f:
                self.face_database = pickle.load(f)
        else:
            self.face_database = {}
            print("\n⚠️  No face database found. Create one with add_face_to_database()")
   
    def save_face_database(self):
        """Save face database to file"""
        with open(self.face_database_path, 'wb') as f:
            pickle.dump(self.face_database, f)
        print(f"✓ Face database saved: {len(self.face_database)} faces")
   
    def add_face_to_database(self, image_path, person_name):
        """
        Add a person's face to the recognition database
       
        Args:
            image_path: Path to person's photo (clear face shot)
            person_name: Name/ID of the person
        """
        if not self.use_insightface:
            print("❌ InsightFace not available")
            return False
       
        img = cv2.imread(image_path)
        if img is None:
            print(f"❌ Cannot read image: {image_path}")
            return False
       
        faces = self.face_app.get(img)
        if len(faces) == 0:
            print(f"❌ No face detected in {image_path}")
            return False
       
        # Use first detected face
        face = faces[0]
        embedding = face.embedding
       
        self.face_database[person_name] = {
            'embedding': embedding,
            'added_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
       
        self.save_face_database()
        print(f"✓ Added {person_name} to database")
        return True
   
    def recognize_face(self, face_embedding, threshold=0.4):
        """Match face against database"""
        if not self.face_database:
            return None, 0.0
       
        best_match = None
        best_similarity = 0.0
       
        for name, data in self.face_database.items():
            db_embedding = data['embedding']
            similarity = np.dot(face_embedding, db_embedding) / (
                np.linalg.norm(face_embedding) * np.linalg.norm(db_embedding)
            )
           
            if similarity > best_similarity and similarity > threshold:
                best_similarity = similarity
                best_match = name
       
        return best_match, best_similarity
   
    def _move_to_device(self, inputs):
        """Move tensors to device"""
        return {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
   
    def analyze_scene_blip2(self, frame):
        """Scene description with BLIP-2"""
        if not self.use_blip2:
            return "Scene analysis unavailable"
       
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb).resize((384, 384))
           
            inputs = self.blip2_processor(image, return_tensors="pt")
            inputs = self._move_to_device(inputs)
           
            with torch.no_grad():
                generated = self.blip2_model.generate(**inputs, max_new_tokens=50)
           
            desc = self.blip2_processor.decode(generated[0], skip_special_tokens=True)
            return desc.strip()
        except:
            return "Analysis failed"
   
    def detect_anomaly(self, person_crop):
        """
        Detect suspicious/anomalous behavior using CLIP
        Returns: (is_anomaly, action_type, confidence)
        """
        if not self.use_clip or person_crop is None or person_crop.size == 0:
            return False, "normal", 0.0
       
        try:
            pil = Image.fromarray(cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB))
           
            # Classify action: normal vs suspicious
            all_actions = self.normal_actions + self.suspicious_actions
           
            inputs = self.clip_processor(text=all_actions, images=pil, return_tensors="pt", padding=True)
            inputs = self._move_to_device(inputs)
           
            with torch.no_grad():
                img_emb = self.clip_model.get_image_features(pixel_values=inputs["pixel_values"])
                txt_emb = self.clip_model.get_text_features(input_ids=inputs["input_ids"])
                img_emb = F.normalize(img_emb, dim=-1)
                txt_emb = F.normalize(txt_emb, dim=-1)
                sims = (img_emb @ txt_emb.T).squeeze(0)
                probs = torch.softmax(sims, dim=0)
               
                best_idx = torch.argmax(probs).item()
                confidence = probs[best_idx].item()
               
                action = all_actions[best_idx]
                is_anomaly = best_idx >= len(self.normal_actions)
           
            return is_anomaly, action, confidence
        except:
            return False, "normal", 0.0
   
    def detect_clothing_clip(self, person_crop):
        """Clothing color detection"""
        if not self.use_clip or person_crop is None or person_crop.size == 0:
            return "unknown", 0.0
       
        h, w = person_crop.shape[:2]
        if h < 40 or w < 20:
            return "unknown", 0.0
       
        try:
            upper = person_crop[:int(h*0.5), :]
            pil = Image.fromarray(cv2.cvtColor(upper, cv2.COLOR_BGR2RGB))
           
            colors = ["red", "blue", "green", "yellow", "black", "white",
                     "orange", "purple", "pink", "gray", "brown"]
            texts = [f"{c} clothing" for c in colors]
           
            inputs = self.clip_processor(text=texts, images=pil, return_tensors="pt", padding=True)
            inputs = self._move_to_device(inputs)
           
            with torch.no_grad():
                img_emb = self.clip_model.get_image_features(pixel_values=inputs["pixel_values"])
                txt_emb = self.clip_model.get_text_features(input_ids=inputs["input_ids"])
                img_emb = F.normalize(img_emb, dim=-1)
                txt_emb = F.normalize(txt_emb, dim=-1)
                sims = (img_emb @ txt_emb.T).squeeze(0)
                probs = torch.softmax(sims, dim=0)
                best_idx = torch.argmax(probs).item()
                conf = probs[best_idx].item()
           
            return colors[best_idx], conf
        except:
            return "unknown", 0.0
   
    def analyze_face_insightface(self, person_crop):
        """Face analysis with InsightFace - NO AGE DETECTION"""
        if not self.use_insightface or person_crop is None or person_crop.size == 0:
            return None
       
        try:
            faces = self.face_app.get(person_crop)
           
            if len(faces) == 0:
                return None
           
            face = faces[0]
           
            # Basic attributes
            gender = "Male" if face.gender == 1 else "Female"
           
            # Recognize face from database
            recognized_name, similarity = self.recognize_face(face.embedding)
           
            return {
                'gender': gender,
                'recognized_name': recognized_name,
                'similarity': f"{similarity:.2f}" if recognized_name else "0.00",
                'bbox': face.bbox.astype(int).tolist()
            }
        except:
            return None
   
    def create_alert(self, person_id, anomaly_type, confidence, frame, person_crop):
        """Create alert for suspicious activity and save screenshot"""
        timestamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')
        alert = {
            'timestamp': timestamp,
            'person_id': person_id,
            'anomaly_type': anomaly_type,
            'confidence': f"{confidence:.2f}",
            'severity': 'HIGH' if confidence > 0.85 else 'MEDIUM'
        }
       
        self.alerts.append(alert)
       
        # Save full frame with alert
        alert_frame_filename = f"alerts/alert_frame_{timestamp}_ID{person_id}.jpg"
        cv2.imwrite(alert_frame_filename, frame)
        alert['frame_image'] = alert_frame_filename
       
        # Save cropped person image
        if person_crop is not None and person_crop.size > 0:
            alert_crop_filename = f"alerts/alert_person_{timestamp}_ID{person_id}.jpg"
            cv2.imwrite(alert_crop_filename, person_crop)
            alert['person_image'] = alert_crop_filename
       
        # Save alerts log
        with open(self.alert_file, 'w') as f:
            json.dump(self.alerts, f, indent=2)
       
        return alert
   
    def analyze_frame(self, frame, frame_number, fps):
        """Main frame analysis with ByteTrack"""
        current_time = frame_number / fps if fps > 0 else 0
       
        # Detect people with ByteTrack tracking
        if self.device == "cpu":
            results = self.yolo_model.track(frame, classes=[0], verbose=False, device='cpu',
                                           persist=True, tracker="bytetrack.yaml")
        else:
            results = self.yolo_model.track(frame, classes=[0], verbose=False,
                                           persist=True, tracker="bytetrack.yaml")
       
        # Scene analysis
        if current_time - self.scene_context['last_update'] >= self.analysis_interval:
            scene_desc = self.analyze_scene_blip2(frame)
            self.scene_context['description'] = scene_desc
            self.scene_context['last_update'] = current_time
       
        descriptions = []
        annotated = frame.copy()
       
        # Process tracked detections
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()
           
            for box, tid, conf in zip(boxes, track_ids, confs):
                if conf < 0.4:
                    continue
               
                x1, y1, x2, y2 = map(int, box)
                w, h = x2-x1, y2-y1
               
                if w < 40 or h < 80:
                    continue
               
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
               
                # Initialize tracking
                if tid not in self.tracked_persons:
                    self.tracked_persons[tid] = {
                        'first_seen': current_time,
                        'last_analyzed': 0,
                        'attributes': {},
                        'anomaly_count': 0
                    }
               
                person_data = self.tracked_persons[tid]
               
                # Periodic analysis
                if current_time - person_data['last_analyzed'] >= self.analysis_interval:
                    # Clothing
                    color, _ = self.detect_clothing_clip(crop)
                   
                    # Face analysis
                    face_data = self.analyze_face_insightface(crop)
                   
                    # Anomaly detection
                    is_anomaly, action, anomaly_conf = self.detect_anomaly(crop)
                   
                    person_data['attributes'] = {
                        'color': color,
                        'face': face_data if face_data else {},
                        'action': action,
                        'is_anomaly': is_anomaly,
                        'anomaly_confidence': anomaly_conf
                    }
                    person_data['last_analyzed'] = current_time
                   
                    # Create alert if anomaly detected with higher threshold
                    if is_anomaly and anomaly_conf > self.alert_threshold:
                        person_data['anomaly_count'] += 1
                        alert = self.create_alert(tid, action, anomaly_conf, frame, crop)
                        print(f"\n🚨 ALERT: {action} detected (ID {tid}) - Confidence: {anomaly_conf:.2f}")
               
                # Build description
                attrs = person_data['attributes']
                face = attrs.get('face', {})
               
                recognized_name = face.get('recognized_name', 'Unknown')
                is_recognized = recognized_name != 'Unknown'
               
                desc = {
                    'person_id': int(tid),
                    'clothing_color': attrs.get('color', 'unknown'),
                    'recognized_as': recognized_name,
                    'similarity': face.get('similarity', '0.00'),
                    'gender': 'N/A' if is_recognized else face.get('gender', 'N/A'),  # Show gender ONLY for unknown
                    'action': attrs.get('action', 'unknown'),
                    'is_anomaly': attrs.get('is_anomaly', False),
                    'anomaly_confidence': f"{attrs.get('anomaly_confidence', 0.0):.2f}",
                    'dwell_time': f"{current_time - person_data['first_seen']:.1f}s",
                    'anomaly_count': person_data['anomaly_count']
                }
               
                descriptions.append(desc)
               
                # Draw annotations
                box_color = (0, 0, 255) if desc['is_anomaly'] else (0, 255, 0)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 3)
               
                # Labels - Different format for recognized vs unknown
                if is_recognized:
                    # Recognized person: ID + Name + Similarity (NO gender)
                    label1 = f"ID:{tid} | {desc['recognized_as']} ({desc['similarity']})"
                else:
                    # Unknown person: ID + Gender + Color
                    label1 = f"ID:{tid} | {desc['gender']} | {desc['clothing_color']}"
               
                cv2.putText(annotated, label1, (x1, y1-25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)
               
                action_label = desc['action'].split()[-2:] if len(desc['action'].split()) > 2 else desc['action']
                if isinstance(action_label, list):
                    action_label = ' '.join(action_label)
               
                label2 = f"{action_label}"
                if desc['is_anomaly']:
                    label2 = f"⚠️ {label2} ({desc['anomaly_confidence']})"
               
                cv2.putText(annotated, label2, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, box_color, 2)
       
        return descriptions, annotated
   
    def log_activity(self, timestamp, frame_num, video_time, descriptions):
        """Log activities"""
        activity = {
            'timestamp': timestamp,
            'frame': frame_num,
            'video_time': video_time,
            'scene_description': self.scene_context.get('description', 'N/A'),
            'people_count': len(descriptions),
            'people': descriptions
        }
        self.activities.append(activity)
       
        # Save JSON
        with open(self.log_file, 'w') as f:
            json.dump(self.activities, f, indent=2)
       
        # Save CSV (removed Age column)
        with open(self.csv_file, 'w') as f:
            f.write("Timestamp,Frame,PersonID,RecognizedAs,Similarity,Gender,Color,Action,IsAnomaly,AnomalyConf,AnomalyCount,DwellTime\n")
            for act in self.activities:
                for p in act['people']:
                    f.write(f"{act['timestamp']},{act['frame']},{p['person_id']},"
                           f"{p['recognized_as']},{p['similarity']},"
                           f"{p['gender']},{p['clothing_color']},"
                           f"{p['action']},{p['is_anomaly']},{p['anomaly_confidence']},"
                           f"{p['anomaly_count']},{p['dwell_time']}\n")
   
    def run(self, source, analysis_interval=50):
        """Run surveillance system"""
        cap = cv2.VideoCapture(source)
       
        if not cap.isOpened():
            print(f"❌ Cannot open source: {source}")
            return
       
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
       
        print("="*75)
        print("📹 SURVEILLANCE ACTIVE")
        print("="*75)
        print(f"Source: {source}")
        print(f"FPS: {fps:.1f}")
        print(f"Analysis: Every {analysis_interval} frames (~{analysis_interval/fps:.1f}s)")
        print(f"Anomaly Threshold: {self.alert_threshold}")
        print(f"Tracker: ByteTrack (Consistent IDs)")
        print("="*75)
        print("Press 'q' to quit | 's' to save snapshot | 'a' to add face to database\n")
       
        frame_count = 0
       
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️  Stream ended")
                    break
               
                if frame_count % analysis_interval == 0:
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    video_time = f"{frame_count/fps:.1f}s"
                   
                    descriptions, annotated = self.analyze_frame(frame, frame_count, fps)
                   
                    if descriptions:
                        self.log_activity(timestamp, frame_count, video_time, descriptions)
                       
                        # Console output
                        print(f"\n⏱️  {timestamp} | Frame {frame_count}")
                        print(f"🎬 Scene: {self.scene_context.get('description', 'N/A')[:60]}...")
                        print(f"👥 People: {len(descriptions)}")
                       
                        for d in descriptions:
                            anomaly_flag = "🚨" if d['is_anomaly'] else "  "
                           
                            if d['recognized_as'] != 'Unknown':
                                # Recognized person: Name only (no gender)
                                person_info = f"[{d['recognized_as']}] | {d['clothing_color']}"
                            else:
                                # Unknown person: Gender + Color
                                person_info = f"{d['gender']} | {d['clothing_color']}"
                           
                            print(f"   {anomaly_flag} ID {d['person_id']}: {person_info} | "
                                  f"{d['action']} | {d['dwell_time']}")
                   
                    cv2.imshow('Advanced Surveillance', annotated)
                else:
                    cv2.imshow('Advanced Surveillance', frame)
               
                frame_count += 1
               
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n⚠️  Stopped by user")
                    break
                elif key == ord('s'):
                    snap_file = f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(snap_file, frame)
                    print(f"📸 Saved: {snap_file}")
       
        finally:
            cap.release()
            cv2.destroyAllWindows()
           
            print("\n" + "="*75)
            print("✅ SESSION COMPLETE")
            print("="*75)
            print(f"📊 Total events: {len(self.activities)}")
            print(f"📊 People tracked: {len(self.tracked_persons)}")
            print(f"🚨 Alerts generated: {len(self.alerts)}")
            print(f"📁 Logs: {self.log_file}")
            print(f"📁 Alerts: {self.alert_file}")
            print("="*75 + "\n")


# ========== MAIN EXECUTION ==========
if __name__ == "__main__":
    system = AdvancedSurveillanceSystem(
        use_blip2=True,
        use_clip=True,
        use_insightface=True,
        device="cpu"
    )
   
    # Choose source
    #source = "sample.mp4"
    source = "http://10.25.32.56:4747/video"
   
    system.run(source, analysis_interval=50)