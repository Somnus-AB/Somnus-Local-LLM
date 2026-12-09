; Somnus AI DevTool: extra uninstall step (electron-builder includes this via nsis.include).
;
; The uninstaller always removes the program and its shortcuts. It then asks whether to delete the user's data too
; (chats, Library, training datasets and the training tools in %USERPROFILE%\.localclaude, plus the window settings in
; %APPDATA%\Somnus AI DevTool). The answer defaults to No. It is never asked, and nothing is deleted, when the
; uninstall is silent or part of an update (installing a new version over an old one).
; Ollama and its models are a separate program and are not touched.

!macro customUnInstall
  IfSilent somnus_keep_data
  ${if} ${isUpdated}
    Goto somnus_keep_data
  ${endIf}
  MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 "Also delete all your Somnus data?$\r$\n$\r$\nThis deletes your chats, Library collections, training datasets and training tools in:$\r$\n$PROFILE\.localclaude$\r$\n$\r$\nIt cannot be undone. Choose No to keep them for a later reinstall.$\r$\n$\r$\nOllama and its models are a separate program and are not removed." /SD IDNO IDNO somnus_keep_data
    RMDir /r "$PROFILE\.localclaude"
    RMDir /r "$APPDATA\Somnus AI DevTool"
  somnus_keep_data:
!macroend
