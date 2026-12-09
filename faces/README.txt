Face gallery: one folder per person, the folder name is the name shown in the preview and events.

    faces\
      Asha Verma\      front.jpg  left.jpg  glasses.jpg
      Ravi\            ravi_1.jpg ravi_2.jpg

- 2 to 5 clear photos per person: face to the camera, good light, face at least ~100 px wide.
- .jpg .jpeg .png .bmp .webp. If a photo has several faces, the largest one is used.
- Or capture from a camera:   .\build\Release\cctv_face.exe enroll "Asha Verma" 0     (0 = laptop webcam)
- Check the result:           .\build\Release\cctv_face.exe list
- Restart cctv_edge after adding or removing photos.

These photos are personal data. Keep this folder out of version control and backups you share.
