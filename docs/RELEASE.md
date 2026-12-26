# 배포·코드 서명 안내

> KStruct는 판매·외부 배포용 제품이 아니므로 이 문서의 서명·공증·릴리스는 **필요할 때만** 쓰는 선택 사항입니다. 인증서를 설정하지 않으면 빌드는 지금처럼 서명 없이 만들어지고, 사내에서 쓰는 데는 문제가 없습니다(처음 실행할 때 Windows/macOS가 한 번 경고할 수 있음).

서명하지 않은 설치 파일은 Windows SmartScreen("Windows의 PC 보호")과 macOS Gatekeeper("확인되지 않은 개발자")에 막힙니다. 빌드는 서명 없이도 되지만, 고객에게 배포하려면 아래 인증서가 필요합니다. 인증서 발급과 계약은 회사가 직접 해야 하는 일이라 코드에는 **비밀값이 있으면 서명하고, 없으면 건너뛰는** 단계만 준비되어 있습니다.

## 1. 필요한 것

| 플랫폼 | 필요한 것 | 비고 |
|---|---|---|
| Windows | 코드 서명 인증서 (.pfx) — OV 또는 EV | EV는 SmartScreen 평판이 바로 생기지만 보통 하드웨어 토큰/클라우드 HSM이 필요. 이 경우 `KSTRUCT_SIGN_COMMAND`로 업체 도구를 부른다 |
| macOS | Apple Developer Program 가입, "Developer ID Application" 인증서 (.p12) | 공증(notarization)에 Apple ID와 앱 암호가 필요 |

## 2. GitHub 저장소 비밀값 (Settings → Secrets and variables → Actions)

| 이름 | 내용 |
|---|---|
| `WINDOWS_CERT_PFX_BASE64` | .pfx 파일을 base64로 인코딩한 문자열 (`base64 -w0 cert.pfx`) |
| `WINDOWS_CERT_PASSWORD` | .pfx 암호 |
| `MACOS_CERT_P12_BASE64` | Developer ID Application 인증서(.p12)의 base64 |
| `MACOS_CERT_PASSWORD` | .p12 암호 |
| `MACOS_SIGN_IDENTITY` | `Developer ID Application: 회사명 (TEAMID)` |
| `APPLE_ID`, `APPLE_TEAM_ID`, `APPLE_APP_PASSWORD` | 공증용 (앱 암호는 appleid.apple.com에서 발급) |
| `ANDROID_KEYSTORE_BASE64`, `ANDROID_KEYSTORE_PASSWORD` | 안드로이드 서명 키(.jks)의 base64와 암호 — [2-1](#2-1-안드로이드-서명-키) |

비밀값이 하나도 없으면 지금처럼 서명 없는 설치 파일이 만들어지고, 빌드 로그에 `note: unsigned build`가 남습니다.

## 2-1. 안드로이드 서명 키

안드로이드는 **같은 키로 서명한 APK만 업데이트로** 설치합니다. 비밀값이 없으면 CI가 빌드마다 임시 키로 서명하므로 설치는 되지만, 다음 버전을 설치하려면 휴대폰에서 이전 앱을 먼저 지워야 합니다(앱 안의 '최근에 연 결과'도 지워짐). 업데이트로 이어지게 하려면 키를 한 번 만들어 저장소 비밀값으로 넣습니다. 구글에 등록하거나 돈을 낼 필요는 없습니다.

```
keytool -genkeypair -v -keystore kstruct.jks -alias kstruct -keyalg RSA -keysize 4096 -validity 10000 -dname "CN=KStruct"
base64 -w0 kstruct.jks      # 이 출력을 ANDROID_KEYSTORE_BASE64에, 정한 암호를 ANDROID_KEYSTORE_PASSWORD에
```

`keytool`은 Java(JDK)에 들어 있습니다. Windows에서는 둘째 줄 대신 PowerShell에서 아래를 실행하면 출력이 클립보드에 복사됩니다.

```
[Convert]::ToBase64String([IO.File]::ReadAllBytes("$PWD\kstruct.jks")) | Set-Clipboard
```

`kstruct.jks`와 암호는 저장소에 넣지 말고 따로 안전하게 보관하세요. 잃어버리면 같은 앱의 업데이트를 다시는 만들 수 없습니다. 별칭은 `kstruct`여야 합니다(다르면 `KSTRUCT_ANDROID_KEY_ALIAS`). 임시 키로 서명한 앱에서 이 키로 처음 넘어갈 때는 한 번 지우고 설치해야 합니다.

로컬 빌드(안드로이드 SDK 필요): `cd android && ./gradlew dist` → `dist/KStruct-<버전>-android.apk`. 키는 `KSTRUCT_ANDROID_KEYSTORE`(파일 경로)와 `KSTRUCT_ANDROID_KEYSTORE_PASSWORD`로 줍니다. 켜져 있는 에뮬레이터나 USB 디버깅 휴대폰에서 `android/smoke.sh dist/KStruct-…-android.apk`로 눌러 볼 수 있습니다.

## 3. 릴리스

```
git tag v0.2.0 && git push origin v0.2.0
```

태그를 푸시하면 CI가 세 OS의 설치 파일과 안드로이드 APK를 만들고(서명·공증 포함), GitHub Release를 만들어 그 파일들과 `SHA256SUMS.txt`를 올립니다. 릴리스 노트는 커밋 목록으로 자동 작성되므로 필요하면 편집합니다.

태그를 푸시할 수 없으면 GitHub의 Actions → build → **Run workflow**(브랜치 `main`)를 누릅니다. 같은 빌드를 돌린 뒤 `release` 작업이 `pyproject.toml`의 버전으로 `v<버전>` 태그와 Release를 만듭니다(그 태그가 이미 있으면 실패하므로 먼저 버전을 올릴 것).

플랫폼 하나가 *취소*되면(예: macOS 러너 미배정) 나머지로 Release를 만들고(Windows·Linux 설치 파일과 APK는 반드시 있어야 함), 빌드·테스트가 *실패*하면 Release를 만들지 않습니다.

## 3-1. 앱 안의 자동 업데이트

앱은 이 저장소의 최신 GitHub Release를 확인해 새 버전을 알려 주고(시작할 때 하루 한 번, 업데이트 창에서 끌 수 있음), '받아서 설치'를 누르면 설치 파일을 받아 `SHA256SUMS.txt`로 검증한 뒤 설치합니다. 그래서 릴리스에는 반드시

- 태그 이름 = `v` + `RELEASE_VERSION`(예: `v0.2.0`; `pyproject.toml`의 버전과 같게 올린 뒤 태그),
- 설치 파일 이름은 `packaging/build.py`가 만드는 그대로(`KStruct-Setup-<버전>.exe`, `KStruct-<버전>-macOS.dmg`, `KStruct-<버전>-linux-<arch>.tar.gz`),
- `SHA256SUMS.txt`

가 있어야 합니다(CI의 `release` 작업이 이렇게 올립니다). 초안·프리릴리스는 `/releases/latest`에 나오지 않으므로 앱이 무시합니다.

저장소(`MinaryHub/KStruct`)는 공개라서 토큰 없이 동작합니다. 회사 전체가 한 인터넷 주소로 나가 GitHub의 비로그인 한도(주소당 시간당 60회)에 걸리면, 권한 없는 토큰을 업데이트 창의 'GitHub 토큰 (선택)'에 넣거나 환경 변수 `KSTRUCT_GITHUB_TOKEN`으로 배포합니다. 저장소를 다시 비공개로 바꾸면 "Contents: Read-only" 토큰이 필요합니다.

## 4. 로컬에서 서명하며 빌드

```
# Windows
set KSTRUCT_SIGN_PFX=C:\certs\kstruct.pfx
set KSTRUCT_SIGN_PASSWORD=...
uv run python packaging/build.py

# macOS
export KSTRUCT_MACOS_IDENTITY="Developer ID Application: 회사명 (TEAMID)"
export KSTRUCT_NOTARY_PROFILE=kstruct-notary   # xcrun notarytool store-credentials 로 만든 프로필
uv run python packaging/build.py
```

## 5. 아직 코드 밖에서 해야 할 일

- **EULA(최종 사용자 사용권 계약)**: 결과에 대한 책임 한계, 사용 범위, 오픈소스 고지 참조를 담아야 하며 법률 검토가 필요합니다. 확정되면 `packaging/windows/kstruct.iss`의 `LicenseFile`을 EULA로 바꾸고(오픈소스 고지는 `[Files]`로 계속 설치), 정보 창에도 연결합니다.
- **macOS 실행 환경**: macOS 러너가 배정되지 않으면 dmg 없이 릴리스됩니다. Windows·Linux·안드로이드는 정상 동작합니다.
