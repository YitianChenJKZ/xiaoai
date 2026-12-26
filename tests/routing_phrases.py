"""Phrases with the route their wording alone should get.

Collected in the third review round by a reviewer and, independently, by the
reviewer who checked those findings (the last two groups were written after
the patterns, to see what they do to phrases they were not written for).
`EngineTests.test_routing_of_collected_phrases` runs them all. A phrase that
has to move from one list to the other is a decision: say why in the commit.
"""

# For the speaker: a title may hold the words of a question, a polite
# command ends in 吗, and only the speaker knows what is on.
TITLES_AND_POLITE_COMMANDS = """
    播放哪吒 播放哪吒的故事 我想听哪吒的故事 播放十万个为什么 播放历史故事
    我想听历史故事 播放你还要我怎样 播放周杰伦的怎么了 能把灯关了吗
    帮我关一下灯好吗 声音能大一点吗 把灯调暗一点可以吗 灯关了吗 空调关了吗
""".split()

# For the speaker: transport, volume, sleep timer, what is playing.
WHAT_IS_PLAYING = """
    下一集 上一集 换个歌 跳过 快进 重播 接着放 再大一点 大一点 小一点
    响一点 太大声了 音量三十 三十分钟后停止播放 半小时后关机 想听周杰伦的歌
    随便放首歌 这是什么歌 这是谁唱的 开始计时 十分钟以后叫我 今天有没有雨
    要带伞吗
""".split()

# For the speaker.
MORE_FOR_THE_SPEAKER = """
    播放谁 播放后来的我们 放一首你怎么舍得我难过 播放什么都不必说
    我想听十万个为什么 播放哪吒之魔童降世 放哪吒 来一首怎样 播放为什么
    播放陈奕迅的好久不见 可以把空调打开吗 能帮我打开电视吗 把声音调小一点好吗
    能不能把灯打开 可以关灯吗 帮我把灯关掉好吗 音量调大一点可以吗 能关一下空调吗
    下一章 快退 从头播放 重新播放 太吵了 声音太大了 小点声 大点声
    音量调到三十 换个台 恢复播放 客厅的灯开着吗 灯开了没 听个故事 来点音乐
    来段相声 来个故事 放一下音乐 我要听周杰伦 随便来首歌 这首歌叫什么名字
    现在放的是什么歌 快进十秒 小一点声 声音大一点 放历史故事 听哪吒的故事
    播放历史上的今天
""".split()

# For the speaker; written after the patterns.
HELD_OUT_FOR_THE_SPEAKER = """
    把空调调到二十五度 空调调低两度 打开加湿器 关闭净化器 开一下风扇
    关掉所有的灯 把卧室的灯调暗 播放儿歌 放一首儿歌 来点轻音乐
    我想听郭德纲的相声 播放小苹果 播放孤勇者 我要听孤勇者 放孤勇者 唱首歌
    唱一首生日快乐歌 给我放首歌 帮我放点音乐 播放今天的新闻 听新闻 放新闻
    播放睡前故事 暂停一下 停一下 别放了 下一首吧 换一首吧 上一曲 声音调大
    声音调小一点 音量调到百分之三十 音量加大 取消静音 定个明天早上六点的闹钟
    取消闹钟 五分钟后提醒我 倒计时十分钟 明天早上八点提醒我开会 提醒我吃药
    明天天气怎么样 今天气温多少度 后天会下雨吗 今天要不要带伞 北京明天天气
    今天空气质量怎么样 今天热不热 关灯吧 开灯吧 把灯打开吧 你能把灯关了吗
    电视开着吗 灯关了没有 声音大一点好不好 音量加一点 音量减一点 音量调到十
    播放周杰伦的七里香 我想听七里香 放一首七里香 播放你快乐吗 播放凤凰传奇的歌
    来首周杰伦的 放点儿歌 帮我播放音乐 请播放下一首 下一首歌吧 播放下一集
    放下一集 一小时后关闭 播放相声 能把空调关了吗 可以帮我把电视打开吗
    麻烦把灯关一下 请把音量调小一点 把声音调大点 pause stop 开车库的灯
    关车库的灯 开会议室的灯 开一盏灯 关上所有的灯 开个空调
""".split()
HELD_OUT_FOR_THE_SPEAKER += [
    "turn on the tv",
    "next song",
    "play jay chou",
    "set a timer for 5 minutes",
    "what's the weather today",
    "volume down",
]

# For the model: they only look like a request to play or switch something.
COOKING_AND_SMALL_TALK = """
    放多少盐 放几勺糖 放冰箱能保存多久 放冰箱还是放外面 放葱还是放蒜
    听说你会讲故事 听说你会唱歌 来聊聊音乐 来聊聊周杰伦的歌 开心的时候看电视
    我想听详细一点的 我想听更多
""".split()

# For the model.
MORE_FOR_THE_MODEL = """
    放多了会咸 放冰箱里 放这儿 来说说新闻 来讲讲这首歌 听说明天有新闻
    来看看这个故事 我想听实话 我想听完整版 关掉空调会更省电吗
    能告诉我空调调到26度省电吗 请问空调调到26度省电吗 可以开着空调睡觉吗
    开空调睡觉好吗 灯开着睡觉好吗 楼上太吵了怎么办 这一步可以跳过吗 随便来个笑话
    这是什么 这是谁写的 接着讲 接着说 下一个故事 再讲一个 放哪里 放哪儿好
    听什么歌好呢 你能推荐几首歌吗 换个话题 大一点的孩子适合看什么书
    关于音量的单位是什么 讲讲下一集会发生什么 小一点的房子好还是大一点的好
    我想听听 想听你的意见 要听话 太大了 怎么换台 跳过早餐好吗 重播是什么意思
    换个故事
""".split()

# For the model; written after the patterns.
HELD_OUT_FOR_THE_MODEL = """
    今天星期几 给我讲个故事 你叫什么名字 帮我算一下一百二十乘以三
    一公里等于多少米 鸡蛋怎么煮好吃 水开了以后煮几分钟 然后呢 为什么天是蓝色的
    你会讲笑话吗 我们来玩成语接龙 来玩个游戏吧 来猜谜语 听不懂 听我说 放心
    放学了 我放学回来了 开玩笑的 关你什么事 把这句话翻译成英文
    把刚才的话再说一遍 太吵了怎么睡觉 音乐是怎么产生的 这首诗是谁写的
    这是什么意思 故事讲完了吗 新闻里说的是真的吗 来讲个故事 可以把灯关了再睡吗
    空调开着费电吗 你的声音能好听一点吗 音量是什么意思 音量一直很小怎么回事
    手机两小时后关机是怎么回事 为什么空调关了 谁把灯关了 空调怎么关
    开会用的电视哪个好 关于空调的知识 开车的时候可以听音乐吗 大点的孩子几点睡觉
    放几个鸡蛋 放学后做什么好 听得懂吗 听完了 来了 唱得真好 播放器是什么
    快进是什么意思 下一集讲什么 这是谁的歌迷 我想听听你怎么看 想听实话吗
    换个说法 换个角度想想 跳过这个话题 重播一下你刚才说的 再大一点的城市有哪些
    太吵了是什么意思 接着刚才的说 继续说 恢复体力的方法 小点的声音怎么发出来
    随便说点什么 随便聊聊 定时吃饭好吗 带伞的英文怎么说 开始计划一下周末
    关键是什么 关于客厅的灯 开心地看电视 关心一下空调
""".split()
HELD_OUT_FOR_THE_MODEL += [
    "what is next week's plan",
    "play is a verb, right?",
]

NATIVE = (
    TITLES_AND_POLITE_COMMANDS
    + WHAT_IS_PLAYING
    + MORE_FOR_THE_SPEAKER
    + HELD_OUT_FOR_THE_SPEAKER
)
MODEL = COOKING_AND_SMALL_TALK + MORE_FOR_THE_MODEL + HELD_OUT_FOR_THE_MODEL
