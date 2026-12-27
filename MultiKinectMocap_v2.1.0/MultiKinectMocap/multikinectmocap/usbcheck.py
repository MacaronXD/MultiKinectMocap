"""Which USB host controller does each Kinect v2 hang on?  (Windows, read-only)"""
import base64
import json
import os
import subprocess

from .i18n import T

PS = r"""
$ErrorActionPreference='SilentlyContinue'
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$out=@()
$k=Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match '^USB\\VID_045E&PID_02(C4|D8)\\' }
foreach($d in $k){ $id=$d.InstanceId; $c=$id; $name=''
  for($i=0;$i -lt 12;$i++){ $p=(Get-PnpDeviceProperty -InstanceId $c -KeyName 'DEVPKEY_Device_Parent').Data
    if(-not $p){break}
    if($p -notmatch '^USB'){ $name=(Get-PnpDevice -InstanceId $p).FriendlyName; $c=$p; break }
    $c=$p }
  $out+=[pscustomobject]@{id=$id;ctrl=$c;name=$name} }
$h=Get-PnpDevice -PresentOnly -Class USB | Where-Object { $_.InstanceId -match '^PCI' } | ForEach-Object { [pscustomobject]@{id=$_.InstanceId;name=$_.FriendlyName} }
$u=Test-Path "$env:SystemRoot\System32\drivers\UsbDk.sys"
ConvertTo-Json -Depth 4 -Compress @{kinect=@($out);hosts=@($h);usbdk=$u}
"""


def scan():
    r = subprocess.run(["powershell", "-NoProfile", "-EncodedCommand", base64.b64encode(PS.encode("utf-16-le")).decode()], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=90, creationflags=0x08000000)
    return json.loads(r.stdout.strip().splitlines()[-1])


def describe(d):
    k = [x for x in d.get("kinect") or [] if x]
    h = [x for x in d.get("hosts") or [] if x]
    t = [T("見つかったKinect v2: {v0}台", v0=len(k))]
    groups = {}
    for x in k:
        groups.setdefault(x["ctrl"], []).append(x)
    for i, (c, v) in enumerate(groups.items(), 1):
        t.append(T("  コントローラー{i}: {v1}  ← Kinect {v2}台", i=i, v1=v[0]['name'] or c, v2=len(v)))
    t.append("")
    t.append(T("PCのUSBコントローラー: {v0}個", v0=len(h)))
    t += [T("  ・{v0}", v0=x['name']) for x in h]
    t.append("")
    if not d.get("usbdk"):
        t.append(T("UsbDkが入っていません。setup.batを実行してインストールしてください。"))
    if any(len(v) >= 3 for v in groups.values()):
        t.append(T("3台以上が同じコントローラーにつながっています。帯域が足りないため、増設カードなど別のコントローラーに分けてください。"))
    elif any(len(v) == 2 for v in groups.values()):
        t.append(T("2台が同じコントローラーを共有しています。映像が途切れる場合は、1台を別のコントローラーに移してください。"))
    elif len(k) >= 2:
        t.append(T("すべて別のコントローラーにつながっています。理想的な接続です。"))
    if not k:
        t.append(T("Kinectが見つかりません。電源アダプターとUSB 3.0ポートへの接続を確認してください。"))
    else:
        t.append(T("つないだ台数より少ない場合は、電源アダプターとUSB 3.0ポートへの接続を確認してください。"))
    return "\n".join(t)


def report():
    if os.name != "nt":
        return T("このチェックはWindowsでのみ使えます。")
    try:
        return describe(scan())
    except Exception as e:
        return T("USBの情報を取得できませんでした: {e}", e=e)


def cli():
    print(report())
    print()
    try:
        from .kinect import drain_log, list_serials
        s = list_serials()
        print(T("取り込みドライバーから見えるKinect: {v0}台", v0=len(s)), s)
        print("\n".join(drain_log()))
    except Exception as e:
        print(T("取り込みドライバー:"), e)
    try:
        import onnxruntime as ort
        print(T("AI処理に使えるもの:"), ", ".join(ort.get_available_providers()))
    except Exception as e:
        print("onnxruntime:", e)
    return 0
