Khi duoc yeu cau phat hanh phien ban moi (vi du v1.2):
1. Doc thay doi moi nhat tu `UPGRADE_STATE.md` (hoac `git status` / `git diff` gan nhat).
2. Kiem tra `.gitignore` de khong day `.env`, `rclone.conf`, `credentials.json`, `token.json`, `llm_engine/`, file mo hinh/du lieu nang hoac file rieng tu len GitHub.
3. Neu co file nen/tai lieu nang can chia se qua Google Drive: chay
   `powershell -ExecutionPolicy Bypass -File .\publish.ps1 -DriveFile "<duong-dan-file>" -DriveRemote "project" -DriveFolder "PTA_Public_Releases" -DriveOnly`
   (chi thao tac voi `project:PTA_Public_Releases`, khong dung den hay chia se thu muc cha `projectbro`), roi doc dong `DIRECT_LINK=...` in ra.
4. Cap nhat muc phien ban moi o dau file `CHANGELOG.md` va cap nhat bang link tai trong `README.md` (tao file neu chua co).
5. Chay
   `powershell -ExecutionPolicy Bypass -File .\publish.ps1 -Message "release: <version> - <tom-tat-ngan>" -Version "<version>" -GitRemote "project"`
   Neu bat ky buoc nao loi (xac thuc, file tren 95 MB, trung tag), dung lai ngay va bao nguyen van thong bao loi.