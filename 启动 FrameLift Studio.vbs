Option Explicit
Dim fso, shell, root, py, logFile, command, cmdExe, quote
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
root = fso.GetParentFolderName(WScript.ScriptFullName)
logFile = root & "\webui_work\desktop_start.log"
If Not fso.FolderExists(root & "\webui_work") Then fso.CreateFolder(root & "\webui_work")
py = root & "\torch_interp\python\python.exe"
If Not fso.FileExists(py) Then py = "python"
cmdExe = shell.ExpandEnvironmentStrings("%ComSpec%")
quote = Chr(34)
shell.Environment("PROCESS")("PYTHONUTF8") = "1"
command = quote & cmdExe & quote & " /d /s /c " & quote & quote & py & quote & " " & quote & root & "\start_all.py" & quote & " --desktop > " & quote & logFile & quote & " 2>&1" & quote
shell.Run command, 0, False
