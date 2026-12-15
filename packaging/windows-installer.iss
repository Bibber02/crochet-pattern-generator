; Inno Setup recipe for the Windows installer:  iscc packaging\windows-installer.iss
; Installs for the current user only, so it needs no administrator password.
#define Name "Crochet Pattern Maker"
#ifndef Version
  #define Version "0.17.0"
#endif

[Setup]
AppId={{6C9E2B57-3F0A-4F7B-9B8E-2E1D6C0A7C11}
AppName={#Name}
AppVersion={#Version}
AppPublisher=crochetgen
DefaultDirName={autopf}\{#Name}
DefaultGroupName={#Name}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=Crochet-Pattern-Maker-Setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\{#Name}.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "Put an icon on the desktop"; Flags: checkedonce

[Files]
Source: "..\dist\{#Name}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#Name}"; Filename: "{app}\{#Name}.exe"
Name: "{autodesktop}\{#Name}"; Filename: "{app}\{#Name}.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\{#Name}.exe"; Description: "Start {#Name} now"; Flags: nowait postinstall skipifsilent
