from SMART_SURVEILLANCE_2 import AdvancedSurveillanceSystem
import os

# Initialize system
system = AdvancedSurveillanceSystem(
    use_blip2=False,  # Don't need for database building
    use_clip=False,
    use_insightface=True,
    device="cpu"
)

# Add faces from folder
face_folder = "face_photos"

for person_name in os.listdir(face_folder):
    person_path = os.path.join(face_folder, person_name)
    
    if not os.path.isdir(person_path):
        continue
    
    print(f"\nAdding {person_name}...")
    
    # Add first photo of each person
    photos = [f for f in os.listdir(person_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    if photos:
        photo_path = os.path.join(person_path, photos[0])
        success = system.add_face_to_database(photo_path, person_name)
        
        if success:
            print(f"✓ {person_name} added successfully")
        else:
            print(f"✗ Failed to add {person_name}")

print(f"\n✅ Database complete! {len(system.face_database)} people registered")