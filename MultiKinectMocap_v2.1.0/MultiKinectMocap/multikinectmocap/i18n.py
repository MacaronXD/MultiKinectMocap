"""Interface languages.  T("日本語 {n}", n=3) returns text in the current language that can be re-rendered later.

The Japanese text is the key; the table below holds English, Simplified Chinese and Korean."""

LANGS = [("ja", "日本語"), ("en", "English"), ("zh", "简体中文"), ("ko", "한국어")]
FONTS = {"ja": '"Yu Gothic UI", "Meiryo UI", "Noto Sans CJK JP"', "en": '"Segoe UI", "Yu Gothic UI", "Noto Sans CJK JP"',
         "zh": '"Microsoft YaHei UI", "Microsoft YaHei", "Noto Sans CJK SC"', "ko": '"Malgun Gothic", "Noto Sans CJK KR"'}
_lang = "ja"


def set_language(code):
    global _lang
    _lang = code if code in FONTS else "en"


def language():
    return _lang


def _one(p):
    if isinstance(p, str):
        return str.__str__(p)
    key, kw = p
    if _lang != "ja":
        t = TABLE.get(key)
        if t:
            key = t[("en", "zh", "ko").index(_lang)]
    return key.format(**{k: now(v) for k, v in kw.items()}) if kw else key


class Msg(str):
    """A str that remembers how it was made. Adding keeps the parts, so a whole message can change language."""

    def __new__(cls, parts):
        s = str.__new__(cls, "".join(_one(p) for p in parts))
        s.parts = parts
        return s

    def __add__(self, o):
        return Msg(self.parts + (o.parts if isinstance(o, Msg) else [o]))

    def __radd__(self, o):
        return Msg([o] + self.parts)


def T(key, **kw):
    return Msg([(key, kw)])


def now(x):
    """x rendered in the language selected right now."""
    return Msg(x.parts) if isinstance(x, Msg) else x


TABLE = {
    "Windowsの設定で次の2つを確認してください。\n1. プライバシーとセキュリティ → マイク: 「デスクトップアプリがマイクにアクセスできるようにする」をオン\n2. システム → サウンド → Kinectのマイク(Xbox NUI Sensor)→ オーディオ強化をオフ":
        ("Check these two Windows settings.\n1. Privacy & security → Microphone: turn on \"Let desktop apps access your microphone\"\n2. System → Sound → Kinect microphone (Xbox NUI Sensor) → turn Audio enhancements off",
         "请检查以下两项 Windows 设置。\n1. 隐私和安全性 → 麦克风：打开\"允许桌面应用访问麦克风\"\n2. 系统 → 声音 → Kinect 麦克风（Xbox NUI Sensor）→ 关闭音频增强",
         "Windows 설정에서 다음 두 가지를 확인하세요.\n1. 개인 정보 및 보안 → 마이크: \"데스크톱 앱이 마이크에 액세스하도록 허용\" 켜기\n2. 시스템 → 소리 → Kinect 마이크(Xbox NUI Sensor) → 오디오 향상 기능 끄기"),
    "   人が写っていません":
        ("   No one in view",
         "   画面中没有人",
         "   사람이 보이지 않음"),
    "   足先が写っていません":
        ("   Feet out of view",
         "   脚不在画面内",
         "   발이 보이지 않음"),
    "   頭が写っていません":
        ("   Head out of view",
         "   头不在画面内",
         "   머리가 보이지 않음"),
    "1  接続":
        ("1  Connect",
         "1  连接",
         "1  연결"),
    "2  キャリブレーション":
        ("2  Calibrate",
         "2  校准",
         "2  캘리브레이션"),
    "3  撮影":
        ("3  Record",
         "3  录制",
         "3  촬영"),
    "4  解析":
        ("4  Solve",
         "4  解算",
         "4  분석"),
    "5  書き出し":
        ("5  Export",
         "5  导出",
         "5  내보내기"),
    "中止":
        ("Cancel",
         "取消",
         "취소"),
    "ボーンのみ表示":
        ("Bones only",
         "仅显示骨骼",
         "본만 표시"),
    "カメラ映像を隠し、ボーンだけを表示します (Ctrl+B)":
        ("Hide the camera picture and show only the bones (Ctrl+B)",
         "隐藏摄像头画面，仅显示骨骼 (Ctrl+B)",
         "카메라 영상을 숨기고 본만 표시합니다 (Ctrl+B)"),
    "再生":
        ("Play",
         "播放",
         "재생"),
    "カメラ{v0}":
        ("Camera {v0}",
         "摄像头{v0}",
         "카메라 {v0}"),
    "カメラ映像を表示":
        ("Show camera picture",
         "显示摄像头画面",
         "카메라 영상 표시"),
    "Kinectを接続":
        ("Connect the Kinects",
         "连接 Kinect",
         "Kinect 연결"),
    "使うKinect v2(1〜8台)をすべてPCに接続してから押してください。初回はAIモデル(数百MB)をダウンロードします。":
        ("Plug every Kinect v2 you want to use (1 to 8) into this PC, then press the button. The first time, the AI models (a few hundred MB) are downloaded.",
         "请先把要使用的 Kinect v2（1～8 台）全部接到电脑上，再点击按钮。首次使用时会下载 AI 模型（数百 MB）。",
         "사용할 Kinect v2(1~8대)를 모두 PC에 연결한 뒤 누르세요. 처음에는 AI 모델(수백 MB)을 다운로드합니다."),
    "つながっている全部":
        ("All connected",
         "所有已连接的设备",
         "연결된 전체"),
    "{k}台":
        ("{k}",
         "{k} 台",
         "{k}대"),
    "使う台数":
        ("Kinects to use",
         "使用台数",
         "사용할 대수"),
    "Kinectに接続":
        ("Connect to Kinect",
         "连接 Kinect",
         "Kinect에 연결"),
    "デモで試す(Kinect不要)":
        ("Try the demo (no Kinect needed)",
         "试用演示（无需 Kinect）",
         "데모 체험(Kinect 불필요)"),
    "切断":
        ("Disconnect",
         "断开连接",
         "연결 해제"),
    "カラー画像の明るさ(露光)":
        ("Colour picture brightness (exposure)",
         "彩色画面亮度（曝光）",
         "컬러 영상 밝기(노출)"),
    "明るくすると動きがぶれやすくなります。できるだけ部屋の照明を明るくして、値は16ms前後にしてください。":
        ("Brighter pictures blur more when you move. Light the room as well as you can and keep this near 16 ms.",
         "画面越亮，动作越容易模糊。请尽量把房间照亮，并将数值保持在 16 ms 左右。",
         "밝게 하면 움직임이 흐려지기 쉽습니다. 방을 최대한 밝게 하고 값은 16ms 정도로 두세요."),
    "3D画面に点群を表示":
        ("Show point cloud in the 3D view",
         "在 3D 画面中显示点云",
         "3D 화면에 포인트 클라우드 표시"),
    "USB接続をチェック":
        ("Check USB connection",
         "检查 USB 连接",
         "USB 연결 확인"),
    "キャリブレーション":
        ("Calibration",
         "校准",
         "캘리브레이션"),
    "道具は不要です。1人で撮影範囲の中央に立ち、開始後に次の動きをしてください。\n\n・直径1.5mほどの円を、ゆっくり2周歩く\n・途中で両腕を上げ下げし、1回しゃがむ\n・全カメラに頭から足先まで写る範囲で動く":
        ("No tools needed. One person stands in the middle of the capture area and, once it starts, does the following.\n\n・Walk slowly twice around a circle about 1.5 m wide\n・Along the way, raise and lower both arms and squat once\n・Stay where every camera sees you from head to toe",
         "不需要任何工具。一个人站在拍摄范围中央，开始后做以下动作。\n\n・沿直径约 1.5 m 的圆慢慢走两圈\n・途中双臂抬起再放下，并下蹲一次\n・始终保持从头到脚都在所有摄像头的画面内",
         "도구는 필요 없습니다. 한 사람이 촬영 범위 중앙에 서서, 시작되면 다음과 같이 움직이세요.\n\n・지름 약 1.5m의 원을 천천히 두 바퀴 걷기\n・도중에 양팔을 올렸다 내리고 한 번 쪼그려 앉기\n・모든 카메라에 머리부터 발끝까지 보이는 범위에서 움직이기"),
    " 秒後に開始":
        (" s until start",
         " 秒后开始",
         "초 후 시작"),
    " 秒間":
        (" s long",
         " 秒",
         "초 동안"),
    "キャリブレーション開始":
        ("Start calibration",
         "开始校准",
         "캘리브레이션 시작"),
    "Kinectを少しでも動かしたら、もう一度行ってください。":
        ("Do this again whenever a Kinect has been moved, even slightly.",
         "只要 Kinect 稍有移动，就请重新校准。",
         "Kinect를 조금이라도 움직였다면 다시 하세요."),
    "撮影":
        ("Record",
         "录制",
         "촬영"),
    "テイク名(省略可)":
        ("Take name (optional)",
         "录制名称（可选）",
         "테이크 이름(선택)"),
    "録画開始  (Ctrl+R)":
        ("Start recording  (Ctrl+R)",
         "开始录制  (Ctrl+R)",
         "녹화 시작  (Ctrl+R)"),
    "リアルタイムのなめらかさ":
        ("Live smoothing",
         "实时平滑度",
         "실시간 부드러움"),
    "右にするほど揺れが減り、動きの追従は遅くなります。":
        ("Further right means less jitter, but the motion follows more slowly.",
         "越靠右抖动越少，但动作跟随会变慢。",
         "오른쪽으로 갈수록 떨림이 줄지만 움직임을 따라가는 속도가 느려집니다."),
    "Unity / Unreal / Blenderへリアルタイム送信":
        ("Send live to Unity / Unreal / Blender",
         "实时发送到 Unity / Unreal / Blender",
         "Unity / Unreal / Blender로 실시간 전송"),
    "VMCプロトコルで送信します。受信側でも同じポート番号を設定してください。":
        ("Sent with the VMC protocol. Set the same port number in the receiving app.",
         "使用 VMC 协议发送。请在接收端设置相同的端口号。",
         "VMC 프로토콜로 전송합니다. 받는 쪽에도 같은 포트 번호를 설정하세요."),
    "高精度で解析":
        ("High-accuracy solve",
         "高精度解算",
         "고정밀 분석"),
    "なめらかさ":
        ("Smoothing",
         "平滑度",
         "부드러움"),
    "足のすべりを抑える":
        ("Reduce foot sliding",
         "抑制脚底滑动",
         "발 미끄러짐 줄이기"),
    "解析する":
        ("Solve",
         "开始解算",
         "분석하기"),
    "録画を最初から解析し直すので、リアルタイムより正確です。設定を変えた2回目以降はすぐ終わります。":
        ("The recording is processed again from the start, so this is more accurate than the live result. Solving again with other settings is quick.",
         "会从头重新处理录像，因此比实时结果更准确。更改设置后再次解算会很快完成。",
         "녹화를 처음부터 다시 분석하므로 실시간보다 정확합니다. 설정을 바꾼 두 번째부터는 금방 끝납니다."),
    "フォルダーを開く":
        ("Open folder",
         "打开文件夹",
         "폴더 열기"),
    "録画を削除":
        ("Delete recording",
         "删除录像",
         "녹화 삭제"),
    "書き出し":
        ("Export",
         "导出",
         "내보내기"),
    "使用するPMXモデル(推奨)":
        ("PMX model (recommended)",
         "要使用的 PMX 模型（推荐）",
         "사용할 PMX 모델(권장)"),
    "選択":
        ("Choose",
         "选择",
         "선택"),
    "足はIKで動かす(接地が安定)":
        ("Legs: IK (steadier on the ground)",
         "用 IK 驱动腿部（着地更稳）",
         "다리를 IK로 움직임(접지 안정)"),
    "足は回転で動かす(IKオフ)":
        ("Legs: rotations (IK off)",
         "用旋转驱动腿部（关闭 IK）",
         "다리를 회전으로 움직임(IK 끄기)"),
    "モデルを指定すると、腕の初期角度と脚の長さに合わせて調整します。":
        ("With a model chosen, the motion is adapted to its arm rest angle and leg length.",
         "指定模型后，会按其手臂初始角度和腿长进行调整。",
         "모델을 지정하면 팔의 초기 각도와 다리 길이에 맞춰 조정합니다."),
    "Blenderの場所を指定":
        ("Locate Blender",
         "指定 Blender 的位置",
         "Blender 위치 지정"),
    "書き出す":
        ("Export",
         "导出",
         "내보내기"),
    "FBXの変換に使用: {v0}":
        ("FBX conversion uses: {v0}",
         "用于转换 FBX：{v0}",
         "FBX 변환에 사용: {v0}"),
    "FBXの書き出しにはBlender(無料)が必要です。":
        ("FBX export needs Blender (free).",
         "导出 FBX 需要 Blender（免费）。",
         "FBX로 내보내려면 Blender(무료)가 필요합니다."),
    "録画停止  (Ctrl+R)":
        ("Stop recording  (Ctrl+R)",
         "停止录制  (Ctrl+R)",
         "녹화 중지  (Ctrl+R)"),
    "Kinectに接続すると、ここに動きが表示されます":
        ("Connect a Kinect and your motion appears here",
         "连接 Kinect 后，动作会显示在这里",
         "Kinect에 연결하면 여기에 움직임이 표시됩니다"),
    "手元にKinectがなくても「デモで試す」で全工程を体験できます":
        ("No Kinect at hand? \"Try the demo\" takes you through every step",
         "手边没有 Kinect 时，也可以用\"试用演示\"体验全部流程",
         "Kinect가 없어도 \"데모 체험\"으로 모든 과정을 체험할 수 있습니다"),
    "次は「2 キャリブレーション」です":
        ("Next: 2 Calibrate",
         "接下来请进行「2 校准」",
         "다음은 \"2 캘리브레이션\"입니다"),
    "床の位置を測ると、3Dの動きが表示されます":
        ("Once the floor has been measured, your motion appears in 3D",
         "测量地面位置后，会显示 3D 动作",
         "바닥 위치를 측정하면 3D 움직임이 표시됩니다"),
    "カメラ同士の位置関係を測ると、3Dの動きが表示されます":
        ("Once the camera positions have been measured, your motion appears in 3D",
         "测量摄像头之间的位置关系后，会显示 3D 动作",
         "카메라 사이의 위치 관계를 측정하면 3D 움직임이 표시됩니다"),
    "「解析する」を押すと、ここで結果を確認できます":
        ("Press \"Solve\" to see the result here",
         "点击\"开始解算\"后，可在这里查看结果",
         "\"분석하기\"를 누르면 여기에서 결과를 확인할 수 있습니다"),
    "録画を選んでください":
        ("Choose a recording",
         "请选择录像",
         "녹화를 선택하세요"),
    "うまくいきませんでした":
        ("That did not work",
         "操作未成功",
         "문제가 발생했습니다"),
    "デモを準備中":
        ("Preparing the demo",
         "正在准备演示",
         "데모 준비 중"),
    "AIモデルを読み込み中":
        ("Loading the AI models",
         "正在加载 AI 模型",
         "AI 모델을 불러오는 중"),
    "\n\n確認してください:\n・電源アダプターとUSBケーブルの接続\n・UsbDkがインストール済みか(setup.batで案内)\n・Kinectごとに別のUSB 3.0コントローラーへ接続しているか(「USB接続をチェック」で確認できます)":
        ("\n\nPlease check:\n・the power adapters and USB cables\n・that UsbDk is installed (setup.bat guides you)\n・that each Kinect has its own USB 3.0 controller (\"Check USB connection\" shows this)",
         "\n\n请检查：\n・电源适配器和 USB 线是否接好\n・是否已安装 UsbDk（setup.bat 中有说明）\n・每台 Kinect 是否接在不同的 USB 3.0 控制器上（可用\"检查 USB 连接\"确认）",
         "\n\n확인하세요:\n・전원 어댑터와 USB 케이블 연결\n・UsbDk 설치 여부(setup.bat에서 안내)\n・Kinect마다 다른 USB 3.0 컨트롤러에 연결했는지(\"USB 연결 확인\"에서 볼 수 있음)"),
    "{n}台を使用中":
        ("Kinects in use: {n}",
         "正在使用 {n} 台",
         "{n}대 사용 중"),
    "。{v0}台は起動できませんでした(USBの帯域不足の可能性があります)":
        (". Could not start: {v0} (USB bandwidth may be too low)",
         "。有 {v0} 台无法启动（可能是 USB 带宽不足）",
         ". {v0}대는 시작하지 못했습니다(USB 대역폭 부족일 수 있음)"),
    "。{want}台を選んでいますが、{n}台しか見つかりません":
        (". You chose {want}, but only {n} found",
         "。已选择 {want} 台，但只找到 {n} 台",
         ". {want}대를 선택했지만 {n}대만 찾았습니다"),
    "\n1台では、体の陰に隠れた腕や脚、後ろ向きの動きは崩れやすくなります。":
        ("\nWith one Kinect, limbs hidden behind the body and motion facing away are easily lost.",
         "\n只用一台时，被身体挡住的手脚以及背对镜头的动作容易出错。",
         "\n1대만 쓰면 몸에 가려진 팔다리나 뒤로 돈 동작은 흐트러지기 쉽습니다."),
    "接続中":
        ("Connecting",
         "正在连接",
         "연결 중"),
    "Kinectの接続が何度も切れています。\n":
        ("The Kinect connection keeps dropping.\n",
         "Kinect 的连接多次中断。\n",
         "Kinect 연결이 여러 번 끊겼습니다.\n"),
    "USB接続のチェック":
        ("USB connection check",
         "USB 连接检查",
         "USB 연결 확인"),
    "USB接続を確認中":
        ("Checking the USB connection",
         "正在检查 USB 连接",
         "USB 연결 확인 중"),
    "キャリブレーションがまだです":
        ("Not calibrated yet",
         "尚未校准",
         "아직 캘리브레이션하지 않았습니다"),
    "このまま録画しますか?\n解析する前に、Kinectを動かさずにキャリブレーションを行う必要があります。":
        ("Record anyway?\nYou will have to calibrate before solving, without moving the Kinects in between.",
         "要直接录制吗？\n解算之前需要先校准，期间不能移动 Kinect。",
         "그대로 녹화할까요?\n분석하기 전에 Kinect를 움직이지 않은 상태로 캘리브레이션해야 합니다."),
    "空き容量不足":
        ("Not enough disk space",
         "磁盘空间不足",
         "디스크 공간 부족"),
    "ディスクの空きが{free:.1f}GBしかありません。10GB以上空けてください。":
        ("Only {free:.1f} GB of disk space is left. Please free up at least 10 GB.",
         "磁盘仅剩 {free:.1f} GB。请腾出 10 GB 以上的空间。",
         "디스크 여유 공간이 {free:.1f}GB뿐입니다. 10GB 이상 비워 주세요."),
    "録画を開始できません":
        ("Cannot start recording",
         "无法开始录制",
         "녹화를 시작할 수 없습니다"),
    "録画エラー":
        ("Recording error",
         "录制错误",
         "녹화 오류"),
    "書き込みに失敗しました: ":
        ("Writing failed: ",
         "写入失败：",
         "쓰기에 실패했습니다: "),
    "Kinectの接続が切れました":
        ("Kinect connection lost",
         "Kinect 连接中断",
         "Kinect 연결이 끊겼습니다"),
    "録画中にカメラ{v0}の映像が途切れたため、計算できません。映像が戻ってから、もう一度行ってください。":
        ("The picture from camera {v0} was interrupted while recording, so the calibration cannot be calculated. Wait for the picture to return and try again.",
         "录制期间摄像头{v0}的画面中断，无法计算。请等画面恢复后重试。",
         "녹화 중 카메라 {v0}의 영상이 끊겨 계산할 수 없습니다. 영상이 돌아온 뒤 다시 하세요."),
    "保存しました: {v0}":
        ("Saved: {v0}",
         "已保存：{v0}",
         "저장했습니다: {v0}"),
    "\n書き込みが追いつかず{lost}枚を失いました。SSDに保存してください。":
        ("\nThe disk could not keep up; frames lost: {lost}. Please record to an SSD.",
         "\n写入速度跟不上，丢失了 {lost} 帧。请保存到 SSD。",
         "\n쓰기 속도가 부족해 {lost}프레임을 잃었습니다. SSD에 저장하세요."),
    "録画中にカメラ{v0}の映像が途切れました。":
        ("The picture from camera {v0} was interrupted while recording.",
         "录制期间摄像头{v0}的画面中断过。",
         "녹화 중 카메라 {v0}의 영상이 끊겼습니다."),
    "キャリブレーションを計算中":
        ("Calculating the calibration",
         "正在计算校准",
         "캘리브레이션 계산 중"),
    "先に「1 接続」を済ませてください。":
        ("First finish \"1 Connect\".",
         "请先完成「1 连接」。",
         "먼저 \"1 연결\"을 완료하세요."),
    "まだキャリブレーションしていません。":
        ("Not calibrated yet.",
         "尚未校准。",
         "아직 캘리브레이션하지 않았습니다."),
    "床の位置を測りました。":
        ("The floor has been measured.",
         "已测量地面位置。",
         "바닥 위치를 측정했습니다."),
    "床を見つけられませんでした。床が写る角度にして、やり直してください。":
        ("The floor was not found. Tilt the cameras so that they see the floor, then try again.",
         "未找到地面。请调整角度让地面进入画面，然后重试。",
         "바닥을 찾지 못했습니다. 바닥이 보이도록 각도를 조정한 뒤 다시 하세요."),
    "\n\nKinectの高さ: {v0:.2f}m\n\n実際の高さと大きく違う場合は、やり直してください。":
        ("\n\nKinect height: {v0:.2f} m\n\nIf this is far from the real height, please calibrate again.",
         "\n\nKinect 高度：{v0:.2f} m\n\n如果与实际高度相差很大，请重新校准。",
         "\n\nKinect 높이: {v0:.2f}m\n\n실제 높이와 크게 다르면 다시 하세요."),
    "良好です。":
        ("Good.",
         "良好。",
         "양호합니다."),
    "ずれが大きめです。やり直しをおすすめします。":
        ("The error is rather large. Calibrating again is recommended.",
         "误差偏大，建议重新校准。",
         "오차가 큰 편입니다. 다시 하는 것을 권장합니다."),
    "{t}\n\nずれ: {px:.1f}px\nカメラ間の距離 {d}\n\n実際の距離と大きく違う場合は、やり直してください。":
        ("{t}\n\nError: {px:.1f} px\nCamera distances {d}\n\nIf these are far from the real distances, please calibrate again.",
         "{t}\n\n误差：{px:.1f} px\n摄像头间距 {d}\n\n如果与实际距离相差很大，请重新校准。",
         "{t}\n\n오차: {px:.1f}px\n카메라 간 거리 {d}\n\n실제 거리와 크게 다르면 다시 하세요."),
    "   解析済み":
        ("   solved",
         "   已解算",
         "   분석 완료"),
    "長さ {v0:.1f}秒 / {v1}台 / {gb:.2f}GB":
        ("Length {v0:.1f} s / Kinects: {v1} / {gb:.2f} GB",
         "时长 {v0:.1f} 秒 / {v1} 台 / {gb:.2f} GB",
         "길이 {v0:.1f}초 / {v1}대 / {gb:.2f}GB"),
    "\n表示中はリアルタイムの結果です。解析すると精度が上がります。":
        ("\nThis is the live result. Solving makes it more accurate.",
         "\n当前显示的是实时结果。解算后精度会更高。",
         "\n지금은 실시간 결과입니다. 분석하면 더 정확해집니다."),
    "読み込めませんでした: {e}":
        ("Could not be opened: {e}",
         "无法读取：{e}",
         "불러오지 못했습니다: {e}"),
    "キャリブレーションがありません":
        ("No calibration",
         "没有校准数据",
         "캘리브레이션이 없습니다"),
    "この録画と同じKinect配置のまま「2 キャリブレーション」を行ってから、もう一度解析してください。":
        ("Leave the Kinects exactly where they were for this recording, run \"2 Calibrate\", then solve again.",
         "请保持与这段录像相同的 Kinect 摆放位置，完成「2 校准」后再解算。",
         "이 녹화와 같은 Kinect 배치 그대로 \"2 캘리브레이션\"을 한 뒤 다시 분석하세요."),
    "\n解析が終わりました。":
        ("\nSolved.",
         "\n解算完成。",
         "\n분석이 끝났습니다."),
    "解析中":
        ("Solving",
         "正在解算",
         "분석 중"),
    "「{v0}」を削除しますか?\n録画と解析結果が完全に消え、元に戻せません。":
        ("Delete \"{v0}\"?\nThe recording and its result are erased for good and cannot be restored.",
         "要删除\"{v0}\"吗？\n录像和解算结果将被彻底删除，无法恢复。",
         "\"{v0}\"을(를) 삭제할까요?\n녹화와 분석 결과가 완전히 지워지며 되돌릴 수 없습니다."),
    "{v0:6.2f} / {v1:.2f}秒":
        ("{v0:6.2f} / {v1:.2f} s",
         "{v0:6.2f} / {v1:.2f} 秒",
         "{v0:6.2f} / {v1:.2f}초"),
    "先に「4 解析」で録画を選んでください。":
        ("First choose a recording in \"4 Solve\".",
         "请先在「4 解算」中选择录像。",
         "먼저 \"4 분석\"에서 녹화를 선택하세요."),
    "範囲 {v0:.2f}〜{v1:.2f}秒({v2}フレーム)\nタイムライン両端のつまみで変更できます。":
        ("Range {v0:.2f}–{v1:.2f} s ({v2} frames)\nDrag the handles at both ends of the timeline to change it.",
         "范围 {v0:.2f}～{v1:.2f} 秒（{v2} 帧）\n可拖动时间轴两端的手柄进行更改。",
         "범위 {v0:.2f}~{v1:.2f}초({v2}프레임)\n타임라인 양 끝의 손잡이로 바꿀 수 있습니다."),
    "blender.exe を選択":
        ("Choose blender.exe",
         "选择 blender.exe",
         "blender.exe 선택"),
    "Blender (blender.exe);;すべて (*)":
        ("Blender (blender.exe);;All files (*)",
         "Blender (blender.exe);;所有文件 (*)",
         "Blender (blender.exe);;모든 파일 (*)"),
    "PMXモデルを選択":
        ("Choose a PMX model",
         "选择 PMX 模型",
         "PMX 모델 선택"),
    "MMDモデル (*.pmx)":
        ("MMD model (*.pmx)",
         "MMD 模型 (*.pmx)",
         "MMD 모델 (*.pmx)"),
    "形式を1つ以上選んでください。":
        ("Choose at least one format.",
         "请至少选择一种格式。",
         "형식을 하나 이상 선택하세요."),
    "書き出し先のフォルダー":
        ("Folder to export to",
         "导出文件夹",
         "내보낼 폴더"),
    "{v0}を書き出し中":
        ("Exporting {v0}",
         "正在导出 {v0}",
         "{v0} 내보내는 중"),
    "書き出しました:":
        ("Exported:",
         "已导出：",
         "내보냈습니다:"),
    "書き出し中":
        ("Exporting",
         "正在导出",
         "내보내는 중"),
    "録画中です。ゆっくり歩いてください。":
        ("Recording. Please walk slowly.",
         "正在录制，请慢慢走动。",
         "녹화 중입니다. 천천히 걸으세요."),
    "録画中  {el:.1f}秒  /  {v1:.2f}GB":
        ("Recording  {el:.1f} s  /  {v1:.2f} GB",
         "正在录制  {el:.1f} 秒  /  {v1:.2f} GB",
         "녹화 중  {el:.1f}초  /  {v1:.2f}GB"),
    "処理が停止しました":
        ("Processing stopped",
         "处理已停止",
         "처리가 중지되었습니다"),
    "詳しい内容は data/log.txt にあります。":
        ("Details are in data/log.txt.",
         "详细信息请查看 data/log.txt。",
         "자세한 내용은 data/log.txt에 있습니다."),
    "停止":
        ("Stop",
         "停止",
         "정지"),
    "未接続":
        ("Not connected",
         "未连接",
         "연결 안 됨"),
    "デモ":
        ("Demo",
         "演示",
         "데모"),
    "Kinect {v0}台":
        ("Kinects: {v0}",
         "Kinect {v0} 台",
         "Kinect {v0}대"),
    "検出 {v0} fps":
        ("Tracking {v0} fps",
         "检测 {v0} fps",
         "검출 {v0} fps"),
    "遅れ {v0:.0f} ms":
        ("Delay {v0:.0f} ms",
         "延迟 {v0:.0f} ms",
         "지연 {v0:.0f} ms"),
    "カメラ{v0}と他のカメラに、同時に体が写っている場面が足りません。全カメラから全身が見える中央付近で、もう一度ゆっくり歩いてください。":
        ("There are not enough moments where camera {v0} and another camera see the body at the same time. Walk slowly once more near the middle, where every camera sees your whole body.",
         "摄像头{v0}与其他摄像头同时拍到身体的画面不足。请在所有摄像头都能看到全身的中央附近，再慢慢走一次。",
         "카메라 {v0}와(과) 다른 카메라에 몸이 동시에 보이는 장면이 부족합니다. 모든 카메라에 전신이 보이는 중앙 부근에서 다시 천천히 걸으세요."),
    "映像から関節を検出中":
        ("Finding joints in the video",
         "正在从画面中检测关节",
         "영상에서 관절 검출 중"),
    "録画が短すぎます。20秒以上歩いてください。":
        ("The recording is too short. Please walk for at least 20 seconds.",
         "录像太短。请走动 20 秒以上。",
         "녹화가 너무 짧습니다. 20초 이상 걸으세요."),
    "カメラ位置を計算中":
        ("Calculating camera positions",
         "正在计算摄像头位置",
         "카메라 위치 계산 중"),
    "足がほとんど写っていません。足先まで全カメラに入るように、Kinectの向きか距離を調整してください。":
        ("The feet are hardly visible. Turn or move the Kinects so that every camera sees you down to your toes.",
         "几乎拍不到脚。请调整 Kinect 的方向或距离，让所有摄像头都能拍到脚尖。",
         "발이 거의 보이지 않습니다. 모든 카메라에 발끝까지 들어오도록 Kinect의 방향이나 거리를 조정하세요."),
    "この録画のKinectは、現在のキャリブレーションに含まれていません。":
        ("The Kinects of this recording are not part of the current calibration.",
         "这段录像所用的 Kinect 不在当前校准中。",
         "이 녹화에 쓴 Kinect가 현재 캘리브레이션에 포함되어 있지 않습니다."),
    "録画が短すぎます。":
        ("The recording is too short.",
         "录像太短。",
         "녹화가 너무 짧습니다."),
    "人物を検出できませんでした。":
        ("No person was found.",
         "未检测到人物。",
         "사람을 찾지 못했습니다."),
    "動き全体を最適化中":
        ("Optimising the whole motion",
         "正在优化整体动作",
         "전체 움직임 최적화 중"),
    "骨の回転を計算中":
        ("Calculating bone rotations",
         "正在计算骨骼旋转",
         "본 회전 계산 중"),
    "AIモデルをダウンロード中 {v0:.0f}/{v1:.0f} MB":
        ("Downloading AI model {v0:.0f}/{v1:.0f} MB",
         "正在下载 AI 模型 {v0:.0f}/{v1:.0f} MB",
         "AI 모델 다운로드 중 {v0:.0f}/{v1:.0f} MB"),
    "AIモデルをダウンロードできませんでした。インターネット接続を確認してください。\n":
        ("The AI model could not be downloaded. Please check your internet connection.\n",
         "无法下载 AI 模型。请检查网络连接。\n",
         "AI 모델을 다운로드하지 못했습니다. 인터넷 연결을 확인하세요.\n"),
    "見つかったKinect v2: {v0}台":
        ("Kinect v2 found: {v0}",
         "找到的 Kinect v2：{v0} 台",
         "찾은 Kinect v2: {v0}대"),
    "  コントローラー{i}: {v1}  ← Kinect {v2}台":
        ("  Controller {i}: {v1}  ← Kinects: {v2}",
         "  控制器{i}：{v1}  ← Kinect {v2} 台",
         "  컨트롤러 {i}: {v1}  ← Kinect {v2}대"),
    "PCのUSBコントローラー: {v0}個":
        ("USB controllers in this PC: {v0}",
         "电脑的 USB 控制器：{v0} 个",
         "PC의 USB 컨트롤러: {v0}개"),
    "  ・{v0}":
        ("  ・{v0}",
         "  ・{v0}",
         "  ・{v0}"),
    "UsbDkが入っていません。setup.batを実行してインストールしてください。":
        ("UsbDk is not installed. Run setup.bat to install it.",
         "未安装 UsbDk。请运行 setup.bat 进行安装。",
         "UsbDk가 설치되어 있지 않습니다. setup.bat을 실행해 설치하세요."),
    "3台以上が同じコントローラーにつながっています。帯域が足りないため、増設カードなど別のコントローラーに分けてください。":
        ("Three or more Kinects share one controller. That is more than its bandwidth allows; move some to another controller, such as an add-in card.",
         "有 3 台以上接在同一个控制器上，带宽不足。请分接到扩展卡等其他控制器。",
         "3대 이상이 같은 컨트롤러에 연결되어 대역폭이 부족합니다. 확장 카드 등 다른 컨트롤러로 나누세요."),
    "2台が同じコントローラーを共有しています。映像が途切れる場合は、1台を別のコントローラーに移してください。":
        ("Two Kinects share one controller. If the picture breaks up, move one of them to another controller.",
         "有 2 台共用同一个控制器。如果画面中断，请把其中一台接到其他控制器。",
         "2대가 같은 컨트롤러를 함께 쓰고 있습니다. 영상이 끊기면 1대를 다른 컨트롤러로 옮기세요."),
    "すべて別のコントローラーにつながっています。理想的な接続です。":
        ("Every Kinect has its own controller. This is the ideal setup.",
         "每台都接在不同的控制器上，这是理想的连接方式。",
         "모두 서로 다른 컨트롤러에 연결되어 있습니다. 이상적인 연결입니다."),
    "Kinectが見つかりません。電源アダプターとUSB 3.0ポートへの接続を確認してください。":
        ("No Kinect found. Check the power adapters and that they are plugged into USB 3.0 ports.",
         "未找到 Kinect。请检查电源适配器以及是否接在 USB 3.0 端口上。",
         "Kinect를 찾을 수 없습니다. 전원 어댑터와 USB 3.0 포트 연결을 확인하세요."),
    "つないだ台数より少ない場合は、電源アダプターとUSB 3.0ポートへの接続を確認してください。":
        ("If this is fewer than you plugged in, check the power adapters and the USB 3.0 ports.",
         "如果少于实际连接的台数，请检查电源适配器和 USB 3.0 端口的连接。",
         "연결한 대수보다 적으면 전원 어댑터와 USB 3.0 포트 연결을 확인하세요."),
    "このチェックはWindowsでのみ使えます。":
        ("This check only works on Windows.",
         "此检查仅适用于 Windows。",
         "이 확인은 Windows에서만 쓸 수 있습니다."),
    "USBの情報を取得できませんでした: {e}":
        ("Could not read the USB information: {e}",
         "无法获取 USB 信息：{e}",
         "USB 정보를 가져오지 못했습니다: {e}"),
    "取り込みドライバーから見えるKinect: {v0}台":
        ("Kinects seen by the capture driver: {v0}",
         "采集驱动可见的 Kinect：{v0} 台",
         "캡처 드라이버에서 보이는 Kinect: {v0}대"),
    "取り込みドライバー:":
        ("Capture driver:",
         "采集驱动：",
         "캡처 드라이버:"),
    "AI処理に使えるもの:":
        ("Available for AI:",
         "可用于 AI 处理：",
         "AI 처리에 쓸 수 있는 장치:"),
    "Kinectの取り込みはWindowsでのみ動作します。":
        ("Kinect capture only works on Windows.",
         "Kinect 采集仅适用于 Windows。",
         "Kinect 캡처는 Windows에서만 작동합니다."),
    "k2bridge.dll を読み込めません。\n":
        ("k2bridge.dll could not be loaded.\n",
         "无法加载 k2bridge.dll。\n",
         "k2bridge.dll을 불러오지 못했습니다.\n"),
    "Kinect v2が見つかりません。":
        ("No Kinect v2 found.",
         "未找到 Kinect v2。",
         "Kinect v2를 찾을 수 없습니다."),
    "Kinect {v0}/{v1} ({s}) を起動しています…":
        ("Starting Kinect {v0}/{v1} ({s})…",
         "正在启动 Kinect {v0}/{v1}（{s}）…",
         "Kinect {v0}/{v1} ({s}) 시작 중…"),
    "Kinectは見つかりましたが、起動できませんでした。":
        ("The Kinects were found but could not be started.",
         "找到了 Kinect，但无法启动。",
         "Kinect를 찾았지만 시작하지 못했습니다."),
    "停止しました":
        ("Stopped",
         "已停止",
         "중지됨"),
    "切断: 再接続中":
        ("Lost: reconnecting",
         "已断开：正在重连",
         "끊김: 재연결 중"),
    "PMX形式のモデルではありません(PMDは未対応です。PMXEditorでPMXに変換してください)。":
        ("This is not a PMX model (PMD is not supported; convert it to PMX with PMXEditor).",
         "这不是 PMX 格式的模型（不支持 PMD，请用 PMXEditor 转换为 PMX）。",
         "PMX 형식 모델이 아닙니다(PMD는 지원하지 않습니다. PMXEditor로 PMX로 변환하세요)."),
    "VMDは30fpsのモーションが必要です。":
        ("VMD needs a motion at 30 fps.",
         "VMD 需要 30 fps 的动作。",
         "VMD에는 30fps 모션이 필요합니다."),
    "FBXの書き出しにはBlenderが必要です。blender.org から無料版をインストールしてください。":
        ("FBX export needs Blender. Install the free version from blender.org.",
         "导出 FBX 需要 Blender。请从 blender.org 安装免费版。",
         "FBX로 내보내려면 Blender가 필요합니다. blender.org에서 무료 버전을 설치하세요."),
    "BlenderでのFBX変換に失敗しました。\n":
        ("Blender could not convert the motion to FBX.\n",
         "Blender 转换 FBX 失败。\n",
         "Blender에서 FBX 변환에 실패했습니다.\n"),
    "はい": ("Yes", "是", "예"),
    "いいえ": ("No", "否", "아니요"),
    "表示言語": ("Language", "显示语言", "표시 언어"),
    "サブPCのKinectも使う":
        ("Also use the sub PCs' Kinects",
         "同时使用副电脑的 Kinect",
         "서브 PC의 Kinect도 사용"),
    "サブPCから録画を受け取る":
        ("Get the recording from the sub PC",
         "从副电脑接收录像",
         "서브 PC에서 녹화 받기"),
    "サブPCから録画を受け取り中":
        ("Receiving the recording from the sub PC",
         "正在从副电脑接收录像",
         "서브 PC에서 녹화를 받는 중"),
    "サブPCでは、つないだKinectの映像をメインPCへ送ります。録画はこのPCに高画質で保存され、録画が終わるとメインPCへ送られます。":
        ("A sub PC sends the picture of its Kinects to the main PC. Recordings are saved at full quality on this PC and sent to the main PC when they end.",
         "副电脑会把所连 Kinect 的画面发送到主电脑。录像以高画质保存在本机，录制结束后会发送到主电脑。",
         "서브 PC는 연결된 Kinect의 영상을 메인 PC로 보냅니다. 녹화는 이 PC에 고화질로 저장되고, 녹화가 끝나면 메인 PC로 보내집니다."),
    "サブPCとして開始":
        ("Start as sub PC",
         "作为副电脑启动",
         "서브 PC로 시작"),
    "このPC: {n}台":
        ("This PC: {n}",
         "本机：{n} 台",
         "이 PC: {n}대"),
    "サブPC {name}: {link}":
        ("Sub PC {name}: {link}",
         "副电脑 {name}：{link}",
         "서브 PC {name}: {link}"),
    "このPCの役割":
        ("Role of this PC",
         "本机的角色",
         "이 PC의 역할"),
    "見つからないとき: サブPCのIPアドレス":
        ("If not found: IP address of the sub PC",
         "找不到时：副电脑的 IP 地址",
         "찾지 못할 때: 서브 PC의 IP 주소"),
    "サブPCとして動作中です":
        ("Running as a sub PC",
         "正在作为副电脑运行",
         "서브 PC로 동작 중입니다"),
    "録画の開始・停止と解析は、メインPCで行います":
        ("Start and stop recordings and solve on the main PC",
         "录制的开始、停止以及解算都在主电脑上进行",
         "녹화 시작·중지와 분석은 메인 PC에서 합니다"),
    "サブPCを探しています":
        ("Looking for sub PCs",
         "正在查找副电脑",
         "서브 PC를 찾는 중"),
    "サブPCが見つかりませんでした。サブPCで「サブPCとして開始」を押してあるか、同じネットワークにつながっているかを確認してください。":
        ("No sub PC was found. Check that \"Start as sub PC\" was pressed on the sub PC and that both PCs are on the same network.",
         "未找到副电脑。请确认已在副电脑上点击\"作为副电脑启动\"，并且两台电脑连接在同一网络。",
         "서브 PC를 찾지 못했습니다. 서브 PC에서 \"서브 PC로 시작\"을 눌렀는지, 같은 네트워크에 연결되어 있는지 확인하세요."),
    "サブPC「{name}」の録画を止めています":
        ("Stopping the recording on sub PC \"{name}\"",
         "正在停止副电脑\"{name}\"的录制",
         "서브 PC \"{name}\"의 녹화를 멈추는 중"),
    "サブPCの録画を受け取れませんでした":
        ("Could not get the sub PC's recording",
         "未能接收副电脑的录像",
         "서브 PC의 녹화를 받지 못했습니다"),
    "サブPC「{names}」から録画を受け取れなかったため、キャリブレーションを計算できません。サブPCとの接続を確認して、もう一度行ってください。":
        ("The recording of sub PC \"{names}\" could not be received, so the calibration cannot be calculated. Check the connection to the sub PC and try again.",
         "未能接收副电脑\"{names}\"的录像，无法计算校准。请检查与副电脑的连接后重试。",
         "서브 PC \"{names}\"의 녹화를 받지 못해 캘리브레이션을 계산할 수 없습니다. 서브 PC와의 연결을 확인하고 다시 하세요."),
    "サブPC「{names}」の録画はまだ届いていません。「4 解析」で受け取れます。":
        ("The recording of sub PC \"{names}\" has not arrived yet. You can get it in \"4 Solve\".",
         "副电脑\"{names}\"的录像尚未送达。可在「4 解算」中接收。",
         "서브 PC \"{names}\"의 녹화가 아직 도착하지 않았습니다. \"4 분석\"에서 받을 수 있습니다."),
    "撮影 {v0} fps":
        ("Capture {v0} fps",
         "拍摄 {v0} fps",
         "촬영 {v0} fps"),
    "メインPC(録画・解析)":
        ("Main PC (record and solve)",
         "主电脑（录制和解算）",
         "메인 PC(녹화·분석)"),
    "サブPC(映像を送る)":
        ("Sub PC (send pictures)",
         "副电脑（发送画面）",
         "서브 PC(영상 전송)"),
    "サブPC「{name}」に接続中":
        ("Connecting to sub PC \"{name}\"",
         "正在连接副电脑\"{name}\"",
         "서브 PC \"{name}\"에 연결 중"),
    "サブPC「{name}」: {n}台":
        ("Sub PC \"{name}\": {n}",
         "副电脑\"{name}\"：{n} 台",
         "서브 PC \"{name}\": {n}대"),
    "サブPC「{names}」の録画がまだ届いていません。メインPCとサブPCを接続した状態で「サブPCから録画を受け取る」を押してください。":
        ("The recording of sub PC \"{names}\" has not arrived yet. With the main and sub PC connected, press \"Get the recording from the sub PC\".",
         "副电脑\"{names}\"的录像尚未送达。请在主电脑与副电脑连接的状态下，点击\"从副电脑接收录像\"。",
         "서브 PC \"{names}\"의 녹화가 아직 도착하지 않았습니다. 메인 PC와 서브 PC를 연결한 상태에서 \"서브 PC에서 녹화 받기\"를 누르세요."),
    "サブPC":
        ("Sub PC",
         "副电脑",
         "서브 PC"),
    "ネットワーク":
        ("Network",
         "网络",
         "네트워크"),
    "メインPC「{name}」に接続中({link})":
        ("Connected to main PC \"{name}\" ({link})",
         "已连接到主电脑\"{name}\"（{link}）",
         "메인 PC \"{name}\"에 연결 중({link})"),
    "メインPCからの接続を待っています。\nこのPCの名前: {name}\nIPアドレス: {ips}":
        ("Waiting for the main PC to connect.\nName of this PC: {name}\nIP address: {ips}",
         "正在等待主电脑连接。\n本机名称：{name}\nIP 地址：{ips}",
         "메인 PC의 연결을 기다리는 중입니다.\n이 PC의 이름: {name}\nIP 주소: {ips}"),
    "送信 {fps} fps":
        ("Sending {fps} fps",
         "发送 {fps} fps",
         "전송 {fps} fps"),
    "再接続中":
        ("Reconnecting",
         "正在重新连接",
         "재연결 중"),
    "サブPC「{name}」から録画を受け取れませんでした: {e}":
        ("Could not get the recording from sub PC \"{name}\": {e}",
         "未能从副电脑\"{name}\"接收录像：{e}",
         "서브 PC \"{name}\"에서 녹화를 받지 못했습니다: {e}"),
    "有線LAN":
        ("Wired LAN",
         "有线网络",
         "유선 LAN"),
    "Wi-Fi":
        ("Wi-Fi",
         "Wi-Fi",
         "Wi-Fi"),
    "録画中(このPCに保存)":
        ("Recording (saved on this PC)",
         "正在录制（保存在本机）",
         "녹화 중(이 PC에 저장)"),
    "ポート{p}を使えません。MultiKinectMocapが2つ起動していないか確認してください。":
        ("Port {p} cannot be used. Check that MultiKinectMocap is not running twice.",
         "无法使用端口 {p}。请确认 MultiKinectMocap 没有同时运行两个。",
         "포트 {p}를 사용할 수 없습니다. MultiKinectMocap이 두 개 실행되고 있지 않은지 확인하세요."),
    "サブPC「{name}」から録画を受け取り中 {a:.0f}/{b:.0f} MB({mbs:.0f} MB/s・{link})":
        ("Receiving the recording from sub PC \"{name}\" {a:.0f}/{b:.0f} MB ({mbs:.0f} MB/s, {link})",
         "正在从副电脑\"{name}\"接收录像 {a:.0f}/{b:.0f} MB（{mbs:.0f} MB/s・{link}）",
         "서브 PC \"{name}\"에서 녹화를 받는 중 {a:.0f}/{b:.0f} MB({mbs:.0f} MB/s・{link})"),
    "サブPCとの接続が切れました: 再接続中":
        ("Lost contact with the sub PC: reconnecting",
         "与副电脑的连接已断开：正在重新连接",
         "서브 PC와의 연결이 끊겼습니다: 재연결 중"),
    "足が写らない部屋で使う(上半身モード)":
        ("Legs out of view (upper-body mode)",
         "房间小、拍不到腿时使用（上半身模式）",
         "다리가 안 보이는 방(상반신 모드)"),
    "脚はカメラで測らず、腰の真下に立たせます。しゃがむと膝が曲がります。腰から上が全カメラに写っていれば撮影できます。床が見えないときは、身長から床の高さを推定します。":
        ("The legs are not measured by the cameras but stand under the hips; the knees bend when you squat. Recording works as long as every camera sees you from the waist up. When the floor is not visible, its height is estimated from your height.",
         "腿部不由摄像头测量，而是直立在腰部正下方；下蹲时膝盖会弯曲。只要所有摄像头都能拍到腰部以上即可录制。看不到地面时，会根据身高推算地面高度。",
         "다리는 카메라로 측정하지 않고 허리 바로 아래에 세웁니다. 쪼그려 앉으면 무릎이 굽혀집니다. 모든 카메라에 허리 위가 보이면 촬영할 수 있습니다. 바닥이 보이지 않을 때는 키로 바닥 높이를 추정합니다."),
    "床が見えないため、床の高さは身長から推定しました。":
        ("The floor is not visible, so its height was estimated from your height.",
         "看不到地面，因此根据身高推算了地面高度。",
         "바닥이 보이지 않아 키로 바닥 높이를 추정했습니다."),
    "身長":
        ("Height",
         "身高",
         "키"),
    "脚をまっすぐ伸ばす":
        ("Keep the legs straight",
         "腿部保持伸直",
         "다리를 곧게 펴기"),
    "脚はカメラで測らず、選んだポーズで腰の下に作ります。腰から上が全カメラに写っていれば撮影できます。床が見えないときは、身長から床の高さを推定します。":
        ("The legs are not measured by the cameras; they are built under the hips in the pose you choose. Recording works as long as every camera sees you from the waist up. When the floor is not visible, its height is estimated from your height.",
         "腿部不由摄像头测量，而是按所选姿势生成在腰部下方。只要所有摄像头都能拍到腰部以上即可录制。看不到地面时，会根据身高推算地面高度。",
         "다리는 카메라로 측정하지 않고, 선택한 포즈로 허리 아래에 만듭니다. 모든 카메라에 허리 위가 보이면 촬영할 수 있습니다. 바닥이 보이지 않을 때는 키로 바닥 높이를 추정합니다."),
    "脚のポーズ":
        ("Leg pose",
         "腿部姿势",
         "다리 포즈"),
    "立つ":
        ("Standing",
         "站立",
         "서기"),
    "まっすぐ伸ばす":
        ("Straight",
         "伸直",
         "곧게 펴기"),
    "椅子に座る":
        ("Sitting on a chair",
         "坐在椅子上",
         "의자에 앉기"),
    "壁に寄りかかる":
        ("Leaning on a wall",
         "靠在墙上",
         "벽에 기대기"),
    "腰の真下に立たせます。しゃがむと膝が曲がります。":
        ("The feet stand under the hips; the knees bend when you squat.",
         "双脚站在腰部正下方；下蹲时膝盖会弯曲。",
         "허리 바로 아래에 세웁니다. 쪼그려 앉으면 무릎이 굽혀집니다."),
    "太ももを前に、すねを床へ下ろします。椅子に座ったまま撮るときに使います。":
        ("The thighs point forward and the shins go down to the floor. Use it when recording while seated on a chair.",
         "大腿向前，小腿垂向地面。适合坐在椅子上录制时使用。",
         "허벅지는 앞으로, 정강이는 바닥으로 내립니다. 의자에 앉은 채로 촬영할 때 사용합니다."),
    "足を前に出し、脚をほぼまっすぐにします。壁に背中を預けて撮るときに使います。":
        ("The feet go forward and the legs stay almost straight. Use it when recording while leaning your back against a wall.",
         "双脚向前伸出，腿几乎伸直。适合背靠墙录制时使用。",
         "발을 앞으로 내밀고 다리를 거의 곧게 폅니다. 벽에 등을 기대고 촬영할 때 사용합니다."),
    "膝を曲げず、腰から真下に伸ばします。しゃがむと足が床より下がります。":
        ("The knees stay straight and the legs hang down from the hips. When you squat, the feet go below the floor.",
         "膝盖不弯曲，腿从腰部垂直向下伸直。下蹲时脚会低于地面。",
         "무릎을 굽히지 않고 허리에서 바로 아래로 뻗습니다. 쪼그려 앉으면 발이 바닥보다 내려갑니다."),
    "モデルを表示":
        ("Show a model", "显示模型", "모델 표시"),
    "棒人間の代わりにMMD・VRMなどのモデルを表示します":
        ("Shows an MMD, VRM or other model instead of the stick figure", "用MMD、VRM等模型代替火柴人显示", "막대 인형 대신 MMD·VRM 등의 모델을 표시합니다"),
    "別のモデルを読み込む…":
        ("Load another model…", "加载其他模型…", "다른 모델 불러오기…"),
    "棒人間の表示に戻す":
        ("Back to the stick figure", "恢复火柴人显示", "막대 인형 표시로 돌아가기"),
    "モデルを読み込み中…":
        ("Loading the model…", "正在加载模型…", "모델을 불러오는 중…"),
    "モデル: {v0}":
        ("Model: {v0}", "模型：{v0}", "모델: {v0}"),
    "表示するモデルを選択":
        ("Choose a model to show", "选择要显示的模型", "표시할 모델 선택"),
    "モデル (*.pmx *.pmd *.vrm *.glb *.gltf *.fbx);;すべて (*)":
        ("Models (*.pmx *.pmd *.vrm *.glb *.gltf *.fbx);;All files (*)", "模型 (*.pmx *.pmd *.vrm *.glb *.gltf *.fbx);;所有文件 (*)", "모델 (*.pmx *.pmd *.vrm *.glb *.gltf *.fbx);;모든 파일 (*)"),
    "モデルを読み込めませんでした":
        ("Could not load the model", "无法加载模型", "모델을 불러올 수 없습니다"),
    "このモデルの骨格(腰・腕・脚のボーン)を見つけられませんでした。人型のモデルを選んでください。":
        ("The skeleton of this model (hip, arm and leg bones) could not be found. Please choose a humanoid model.", "找不到此模型的骨骼（腰、手臂、腿的骨骼）。请选择人形模型。", "이 모델의 골격(허리·팔·다리 본)을 찾을 수 없습니다. 인간형 모델을 선택하세요."),
    "PMXファイルではないか、壊れています。":
        ("This is not a PMX file, or it is damaged.", "这不是PMX文件，或者文件已损坏。", "PMX 파일이 아니거나 손상되었습니다."),
    "PMDファイルではないか、壊れています。":
        ("This is not a PMD file, or it is damaged.", "这不是PMD文件，或者文件已损坏。", "PMD 파일이 아니거나 손상되었습니다."),
    "モデルにメッシュが見つかりませんでした。":
        ("No mesh was found in the model.", "模型中没有找到网格。", "모델에서 메시를 찾을 수 없습니다."),
    "FBXモデルの読み込みにはBlenderが必要です。blender.org から無料版をインストールしてください。":
        ("Loading FBX models needs Blender. Please install the free version from blender.org.", "加载FBX模型需要Blender。请从 blender.org 安装免费版本。", "FBX 모델을 불러오려면 Blender가 필요합니다. blender.org에서 무료 버전을 설치하세요."),
    "BlenderでのFBXの読み込みに失敗しました。\n":
        ("Blender could not read the FBX.\n", "Blender读取FBX失败。\n", "Blender에서 FBX를 읽지 못했습니다.\n"),
    "この形式のモデルには対応していません。PMX / PMD / VRM / glTF / GLB / FBX を選んでください。":
        ("This model format is not supported. Please choose PMX / PMD / VRM / glTF / GLB / FBX.", "不支持此格式的模型。请选择 PMX / PMD / VRM / glTF / GLB / FBX。", "이 형식의 모델은 지원하지 않습니다. PMX / PMD / VRM / glTF / GLB / FBX를 선택하세요."),
    "髪・スカートなどを揺らす(物理演算)":
        ("Let hair, skirts and so on sway (physics)", "让头发、裙子等摆动（物理模拟）", "머리카락·치마 등을 흔들기(물리 연산)"),
    "このモデルには揺れものの設定がありません":
        ("This model has no swaying parts set up", "此模型没有设置摆动部件", "이 모델에는 흔들림 설정이 없습니다"),
    "笑顔":
        ("Smile", "笑脸", "웃음"),
    "怒り":
        ("Angry", "生气", "화남"),
    "悲しみ":
        ("Sad", "悲伤", "슬픔"),
    "驚き":
        ("Surprised", "惊讶", "놀람"),
    "ほほえみ":
        ("Gentle smile", "微笑", "미소"),
    "左目ウィンク":
        ("Wink (left eye)", "眨眼（左眼）", "윙크(왼쪽 눈)"),
    "右目ウィンク":
        ("Wink (right eye)", "眨眼（右眼）", "윙크(오른쪽 눈)"),
    "じと目":
        ("Half-closed eyes", "眯眼", "실눈"),
    "ぺろっ":
        ("Tongue out", "吐舌", "메롱"),
    "表情":
        ("Facial expression", "表情", "표정"),
    "まばたき・口の動きをカメラで読み取る":
        ("Blinks and mouth from the cameras", "从摄像头读取眨眼和嘴部动作", "카메라로 눈 깜빡임과 입 움직임 읽기"),
    "マイクの声で口を動かす(口パク)":
        ("Lip sync from the microphone", "用麦克风的声音驱动嘴型（口型同步）", "마이크 목소리로 입 움직이기(립싱크)"),
    "Windowsの既定のマイク":
        ("Windows default microphone", "Windows默认麦克风", "Windows 기본 마이크"),
    "マイクが見つかりません":
        ("No microphone found", "未找到麦克风", "마이크를 찾을 수 없습니다"),
    "数字キーで表情を切り替え(同じキーでもとに戻る)":
        ("Number keys: expressions (same key again: off)", "用数字键切换表情（再按一次同一键恢复）", "숫자 키로 표정 전환(같은 키를 다시 누르면 원래대로)"),
    "普通":
        ("Normal", "普通", "보통"),
    "今の表情: {v0}":
        ("Expression now: {v0}", "当前表情：{v0}", "현재 표정: {v0}"),
    "マイクを開けません":
        ("Cannot open the microphone", "无法打开麦克风", "마이크를 열 수 없습니다"),
    "表情(まばたき・口パク・キー)も書き出す":
        ("Export expressions too (blinks, lips, keys)", "同时导出表情（眨眼、口型、按键）", "표정(깜빡임·립싱크·키)도 내보내기"),
    "表情を解析中":
        ("Analysing facial expressions", "正在分析表情", "표정 분석 중"),
    "撮影する人数: ":
        ("People to capture: ", "拍摄人数：", "촬영 인원: "),
    " 人":
        (" ", "", " 명"),
    "解析する人数: ":
        ("People to analyse: ", "分析人数：", "분석 인원: "),
    "VMCプロトコルで送信します。受信側でも同じポート番号を設定してください。複数人のときは、2人目以降はポート番号+1、+2、+3に送信します。":
        ("Sent with the VMC protocol. Set the same port number in the receiving app. With several people, the 2nd and later go to port +1, +2, +3.", "使用VMC协议发送。接收端也请设置相同的端口号。多人时，第2人及以后发送到端口号+1、+2、+3。", "VMC 프로토콜로 전송합니다. 수신 측에도 같은 포트 번호를 설정하세요. 여러 명일 때 2번째 사람부터는 포트 번호 +1, +2, +3으로 전송합니다."),
    "キャリブレーションは1人で行ってください。ほかの人はKinectに写らない場所で待ってください。":
        ("Calibrate with one person only. Everyone else should wait out of the Kinects' view.", "请由1人进行校准。其他人请在Kinect拍不到的地方等候。", "캘리브레이션은 한 명만 해 주세요. 다른 사람은 Kinect에 찍히지 않는 곳에서 기다려 주세요."),
    "{v0}人目のモデルを選ぶ…":
        ("Choose a model for person {v0}…", "选择第{v0}人的模型…", "{v0}번째 사람의 모델 선택…"),
    "{v0}人を追跡中":
        ("Following {v0} people", "正在追踪{v0}人", "{v0}명 추적 중"),
    " ({v0}人)":
        (" ({v0} people)", "（{v0}人）", " ({v0}명)"),
    "\n{v0}人のモーションができました。":
        ("\nMotions for {v0} people are ready.", "\n已完成{v0}人的动作。", "\n{v0}명의 모션이 완성되었습니다."),
    "{v0}人目を解析中":
        ("Analysing person {v0}", "正在分析第{v0}人", "{v0}번째 사람 분석 중"),
    "人物を見分けています":
        ("Telling the people apart", "正在区分人物", "사람을 구별하는 중"),
    '起動時に新しいバージョンを確認する':
        ('Check for new versions at start-up', '启动时检查新版本', '시작할 때 새 버전 확인'),
    'Pythonの新しいバージョンも確認します。アプリの更新は、配布元のGitHubを入れたときだけ確認します。':
        ('Also checks for a newer Python. App updates are checked only when the GitHub page it is published on is filled in.', '也会检查新版 Python。只有填写了发布用的 GitHub 后才会检查本软件的更新。', '새 Python 버전도 확인합니다. 앱 업데이트는 배포처 GitHub를 입력했을 때만 확인합니다.'),
    '録画の開始と同時に曲を流す':
        ('Play a song when recording starts', '开始录制时同时播放歌曲', '녹화 시작과 동시에 곡 재생'),
    '曲が終わったら録画を止める':
        ('Stop recording when the song ends', '歌曲结束时停止录制', '곡이 끝나면 녹화 중지'),
    '指の動きを読み取る':
        ('Track the fingers', '读取手指动作', '손가락 움직임 읽기'),
    '曲を選択':
        ('Choose a song', '选择歌曲', '곡 선택'),
    '音声 (*.wav *.mp3 *.m4a *.wma);;すべて (*)':
        ('Audio (*.wav *.mp3 *.m4a *.wma);;All (*)', '音频 (*.wav *.mp3 *.m4a *.wma);;全部 (*)', '오디오 (*.wav *.mp3 *.m4a *.wma);;모두 (*)'),
    '指の動きも解析する':
        ('Solve the fingers too', '同时分析手指动作', '손가락 움직임도 분석'),
    '再生するとき曲も流す':
        ('Play the song during playback', '播放时同时播放歌曲', '재생할 때 곡도 재생'),
    '選んだ範囲だけ残す':
        ('Keep only the selected range', '只保留选定范围', '선택한 범위만 남기기'),
    '選んだ範囲をなめらかに':
        ('Smooth the selected range', '平滑选定范围', '선택한 범위 부드럽게'),
    '元に戻す':
        ('Undo', '撤销', '되돌리기'),
    '範囲はタイムライン両端のつまみか、上のボタンで選びます。編集した結果は保存され、書き出しに使われます。「解析する」をやり直すと編集前に戻ります。':
        ('Select the range with the handles at both ends of the timeline or the buttons above. Edits are saved and used for export. Solving again goes back to the unedited motion.', '用时间轴两端的滑块或上面的按钮选择范围。编辑结果会保存并用于导出。重新"分析"会回到编辑前。', "범위는 타임라인 양 끝의 손잡이나 위 버튼으로 선택합니다. 편집 결과는 저장되어 내보내기에 사용됩니다. '분석'을 다시 하면 편집 전으로 돌아갑니다."),
    '{v0:.2f}〜{v1:.2f}秒を残しました。':
        ('Kept {v0:.2f}–{v1:.2f} s.', '已保留 {v0:.2f}〜{v1:.2f} 秒。', '{v0:.2f}~{v1:.2f}초를 남겼습니다.'),
    '{v0:.2f}〜{v1:.2f}秒をなめらかにしました(強さ {v2})。':
        ('Smoothed {v0:.2f}–{v1:.2f} s (strength {v2}).', '已平滑 {v0:.2f}〜{v1:.2f} 秒（强度 {v2}）。', '{v0:.2f}~{v1:.2f}초를 부드럽게 했습니다(강도 {v2}).'),
    'ひとつ前の状態に戻しました。':
        ('Went back one step.', '已恢复到上一步。', '한 단계 전으로 되돌렸습니다.'),
    '曲の始まりを0フレーム目にする':
        ("Make the song's start frame 0", '以歌曲开头为第0帧', '곡의 시작을 0프레임으로'),
    '指の動きも書き出す':
        ('Export the fingers too', '同时导出手指动作', '손가락 움직임도 내보내기'),
    '更新のお知らせ':
        ('Update notices', '更新通知', '업데이트 알림'),
    '今すぐ確認':
        ('Check now', '立即检查', '지금 확인'),
    '音楽に合わせて撮影':
        ('Record to music', '配合音乐拍摄', '음악에 맞춰 촬영'),
    'カウントダウンのあと、録画と同時に曲が始まります。書き出しで曲の始まりを0フレーム目にそろえられます。MMDで使う曲はWAVにしてください。':
        ("After the countdown the song starts together with the recording. On export, the song's start can be made frame 0. For MMD, use a WAV file.", '倒计时后，歌曲与录制同时开始。导出时可以让歌曲开头对齐第0帧。用于MMD的歌曲请使用WAV格式。', '카운트다운 후 녹화와 동시에 곡이 시작됩니다. 내보낼 때 곡의 시작을 0프레임에 맞출 수 있습니다. MMD에서 쓸 곡은 WAV로 해 주세요.'),
    '手と指':
        ('Hands and fingers', '手和手指', '손과 손가락'),
    '手首の向きと指の曲げ伸ばしを、その手がよく見えるカメラで読み取ります。手が小さく写るほど(カメラから遠いほど)精度が下がります。':
        ("Reads the wrist's turn and how the fingers bend from the camera that sees each hand best. The smaller the hand looks (the farther from the camera), the less accurate it is.", '用最清楚拍到该手的摄像头读取手腕朝向和手指的弯曲伸展。手拍得越小（离摄像头越远），精度越低。', '손목 방향과 손가락의 굽힘·펴짐을 그 손이 잘 보이는 카메라로 읽습니다. 손이 작게 찍힐수록(카메라에서 멀수록) 정확도가 떨어집니다.'),
    '確認中…':
        ('Checking…', '正在检查…', '확인 중…'),
    '新しいMultiKinectMocap {v0} があります。':
        ('MultiKinectMocap {v0} is available.', '有新版 MultiKinectMocap {v0}。', '새 MultiKinectMocap {v0}이(가) 있습니다.'),
    '新しいPython {v0} が出ています。setup.bat を実行すると、使うライブラリが対応していれば切り替わります(対応前なら今のままです)。':
        ('Python {v0} is out. Running setup.bat switches to it once the libraries in use support it (until then it stays as it is).', '新版 Python {v0} 已发布。运行 setup.bat 时，如果所用的库已支持就会切换（未支持时保持现状）。', '새 Python {v0}이(가) 나왔습니다. setup.bat을 실행하면 사용하는 라이브러리가 지원할 경우 전환됩니다(지원 전이면 지금 그대로입니다).'),
    '更新があります':
        ('Update available', '有更新', '업데이트 있음'),
    '新しいバージョン':
        ('New version', '新版本', '새 버전'),
    '編集':
        ('Edit', '编辑', '편집'),
    '先にタイムラインで残す範囲を選んでください。':
        ('First select the range to keep on the timeline.', '请先在时间轴上选择要保留的范围。', '먼저 타임라인에서 남길 범위를 선택하세요.'),
    '元に戻せる編集はありません。':
        ('Nothing to undo.', '没有可撤销的编辑。', '되돌릴 편집이 없습니다.'),
    '曲を流して撮影した録画のときに使えます。曲のファイルも同じフォルダーに書き出します。動きが曲より遅れて見えるときは、補正をマイナスにしてください。':
        ('For recordings made with a song. The song file is written to the same folder. If the motion looks late against the song, set a negative correction.', '用于播放歌曲拍摄的录像。歌曲文件也会导出到同一文件夹。如果动作看起来比歌曲慢，请把校正设为负值。', '곡을 틀고 촬영한 녹화에 사용할 수 있습니다. 곡 파일도 같은 폴더에 내보냅니다. 움직임이 곡보다 늦어 보이면 보정을 마이너스로 하세요.'),
    '配布元のGitHub(例: ユーザー名/MultiKinectMocap)':
        ('GitHub it is published on (e.g. user/MultiKinectMocap)', '发布用的 GitHub（例：用户名/MultiKinectMocap）', '배포처 GitHub(예: 사용자명/MultiKinectMocap)'),
    '曲のファイル(WAV・MP3)':
        ('Song file (WAV, MP3)', '歌曲文件（WAV、MP3）', '곡 파일(WAV·MP3)'),
    '新しいMultiKinectMocap {v0} があります。\n配布ページを開きますか?':
        ('MultiKinectMocap {v0} is available.\nOpen its download page?', '有新版 MultiKinectMocap {v0}。\n要打开发布页面吗？', '새 MultiKinectMocap {v0}이(가) 있습니다.\n배포 페이지를 여시겠습니까?'),
    '新しいPython':
        ('New Python', '新版 Python', '새 Python'),
    '新しいPython {v0} が出ています。\nアプリを閉じてから setup.bat を実行すると、使うライブラリが新しいPythonに対応していれば自動で切り替わります。まだ対応していなければ、今の環境のまま使えます。':
        ('Python {v0} is out.\nClose the app and run setup.bat: it switches by itself once the libraries in use support the new Python. Until then the current set-up keeps working.', '新版 Python {v0} 已发布。\n关闭本软件后运行 setup.bat，如果所用的库已支持新版 Python 就会自动切换。尚未支持时，可以继续使用当前环境。', '새 Python {v0}이(가) 나왔습니다.\n앱을 닫고 setup.bat을 실행하면 사용하는 라이브러리가 새 Python을 지원할 경우 자동으로 전환됩니다. 아직 지원하지 않으면 지금 환경 그대로 사용할 수 있습니다.'),
    'ここを開始に':
        ('Start here', '从这里开始', '여기서 시작'),
    'ここを終了に':
        ('End here', '到这里结束', '여기서 끝'),
    '強さ':
        ('Strength', '强度', '강도'),
    '確認できませんでした(インターネット接続を確認してください)。':
        ('Could not check (check the internet connection).', '无法检查（请检查网络连接）。', '확인할 수 없었습니다(인터넷 연결을 확인하세요).'),
    'ずれの補正 ':
        ('Offset ', '偏差校正 ', '어긋남 보정 '),
    '♪ 曲を流して撮影した録画です':
        ('♪ Recorded with a song', '♪ 播放歌曲拍摄的录像', '♪ 곡을 틀고 촬영한 녹화입니다'),
    '最新です。':
        ('Up to date.', '已是最新。', '최신입니다.'),
    '新しいPython {v0} も出ています。':
        ('Python {v0} is out too.', '新版 Python {v0} 也已发布。', '새 Python {v0}도 나왔습니다.'),
    'アプリの更新は、配布元のGitHubを入れると確認できます。':
        ('App updates can be checked once the GitHub page it is published on is filled in.', '填写发布用的 GitHub 后即可检查本软件的更新。', '앱 업데이트는 배포처 GitHub를 입력하면 확인할 수 있습니다.'),
    '指の動きを解析中':
        ('Analysing the fingers', '正在分析手指动作', '손가락 움직임 분석 중'),
}
