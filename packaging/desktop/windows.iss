#ifndef AppVersion
  #error AppVersion must be supplied from the verified source version
#endif
#ifndef SourceDir
  #error SourceDir must be supplied
#endif
#ifndef OutputDir
  #error OutputDir must be supplied
#endif

[Setup]
AppId={{0877C651-A2C0-4B37-9433-97331CD07732}
AppName=PixelCue
AppVersion={#AppVersion}
AppPublisher=Kieran Simkin
AppPublisherURL=https://kieransimkin.co.uk/danceflow/pixelcue/
DefaultDirName={localappdata}\Programs\PixelCue
DefaultGroupName=PixelCue
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=PixelCue-{#AppVersion}-windows-x86_64-setup
SetupIconFile={#SourceDir}\_internal\resources\PixelCue.ico
UninstallDisplayIcon={app}\PixelCue.exe
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes
LicenseFile={#SourceDir}\_internal\resources\LICENSE

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\PixelCue"; Filename: "{app}\PixelCue.exe"

[Run]
Filename: "{app}\PixelCue.exe"; Description: "Start PixelCue"; Flags: nowait postinstall skipifsilent
