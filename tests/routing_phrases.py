"""Phrases with the route their wording alone should get.

Collected in the third review round by a reviewer and, independently, by the
reviewer who checked those findings (the last two groups were written after
the patterns, to see what they do to phrases they were not written for).
The fourth round added a household's list (devices, music, alarms, weather;
questions that only mention them; cooking; children) and a few dozen written
after the patterns once more.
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

# For the speaker: devices, their modes and their state.
DEVICES = """
    把客厅的灯调亮一点 卧室灯关掉 关掉卧室的灯 把灯全关了 帮我把卧室空调打开
    打开扫地机器人 让扫地机器人开始打扫 扫地机器人回去充电 把窗帘拉上 拉开窗帘
    空调温度调高一度 空调开到制冷模式 空调调成制冷 把空调温度调到二十四度
    电视声音小一点 开启睡眠模式 打开回家模式 把热水器温度调到五十度
    净化器开到最大档 风扇调到三档 风扇摇头 灯光调成暖色 把灯调成红色
    关闭所有设备 电视调到中央五台 电视机打开 帮我开下灯 把加湿器关了
    开一下卧室的空调 空调风速调大一点 温度调高一点 台灯亮一点 客厅灯开一下
    开夜灯 打开电风扇 停止扫地 灯太亮了 空调太冷了 把空调关掉吧
    你能帮我开一下客厅的空调吗 麻烦你把电视关了 卧室的空调开着没 窗帘关上了吗
    把洗衣机打开 把亮度调到最低 空调定时两小时 空调两小时后关闭 晚上十点关空调
    打开儿童锁 帮我打开小米电视 电视大声点 把电视声音关了 电视静音 关机
    空调调到27度 30分钟后关灯
""".split()

# For the speaker: something to play, and what is said while it plays.
MUSIC_AND_STORIES = """
    我想听一首轻松的歌 来一首适合睡觉的歌 播放轻音乐 放点摇滚 给宝宝放首摇篮曲
    播放周杰伦的稻香 我要听林俊杰的歌 放一首刘德华的忘情水 听一下新闻联播
    播放凯叔讲故事 我想听凯叔讲故事 放个儿歌 来点背景音乐 唱首歌给我听
    播放白噪音 放点雨声 音乐关掉 把音乐关了 不听了 停下来 声音太小了听不见
    音量调到最大 小声一点 声音再大点 再小声一点 跳到下一首 这首不好听换一首
    收藏这首歌 这首歌是谁唱的 现在放的是谁的歌 这歌叫什么 刚才那首歌叫什么名字
    单曲循环这首歌 快进三十秒 后退十秒 播放我的收藏 我想听点轻松的
    我想听三只小猪 我想听英语儿歌 播放小猪佩奇 放一集小猪佩奇 播放郭德纲的相声
    来段郭德纲的相声 放首英文歌 我想听钢琴曲 播放贝多芬的月光 来点儿歌
    音乐声音小一点 换一首歌 换首周杰伦的 播放下一个 别放了吵死了 暂停一下音乐
    继续放歌 继续放刚才的歌 声音调到百分之五十 音量大点 声音开大点 听歌 放歌
    我想听歌 播放电台 我要听故事 唱一首儿歌 小点儿声 把声音关小点 音量调低两格
    声音最小 静音模式 定一个7点的闹钟 音量调到50
""".split()
MUSIC_AND_STORIES += [
    "播放 Let It Go",
    "Play Let It Go",
    "TURN OFF THE LIGHT",
    "play some Taylor Swift",
    "turn the volume down",
    "stop the music",
    "please turn off the bedroom light",
]

# For the speaker.
ALARMS = """
    定一个明天早上七点的闹钟 明天早上六点半叫我 七点半喊我起床
    设一个二十分钟的倒计时 提醒我明天下午三点开会 明天早上叫我起床 取消所有闹钟
    我定了几点的闹钟 计时三分钟 一个小时后叫我 半个小时以后提醒我收衣服
    等会儿提醒我喝水 每天早上七点叫我起床 帮我定个十分钟的闹钟 闹钟关掉
    五分钟后叫我 两分钟后提醒我关火 八点提醒我吃药
""".split()
ALARMS += [
    "set an alarm for six thirty",
]

# For the speaker.
WEATHER = """
    今天会下雨吗 明天要穿羽绒服吗 现在外面多少度 这个周末天气好吗
    上海今天天气如何 今天有雾霾吗 今天空气怎么样 明天最高温度多少 今天风大吗
    这周会降温吗 明天出门要带伞吗 后天北京下雪吗 明天热不热 今天需要穿外套吗
    外面还在下雨吗 明天几度 今天最低气温是多少 杭州天气 今天天气
""".split()
WEATHER += [
    "is it going to rain tomorrow",
    "what's the weather like in Beijing",
]

# For the speaker; written after the fourth round's patterns.
LATER_FOR_THE_SPEAKER = """
    客厅窗帘拉开一半 把卧室窗帘合上 扫地机器人暂停一下 让扫地机回充
    空调切换到除湿模式 风扇调到自然风 加湿器开到二档 灯太暗了 电视太吵了
    电视声音太大了 电视小声点 重启 给孩子放个睡前故事 给我们来首欢快的歌
    听一下早间新闻 歌关了 把广播关掉 别唱了难听死了 先停一下 你先别说了
    安静一点 再大声点 跳到上一首 这个不好听下一首 取消收藏 循环播放这首
    倒退三十秒 换一首刘德华的 接着放刚才那首歌 今天紫外线强吗 明天穿什么
    周末会升温吗 明天风大不大 今天空气好吗 把窗帘打开 窗帘关一下
    帮我把窗帘拉上好吗 客厅空调开着吗 卧室的灯关了没有 我走的时候空调关了吗
    电视还开着吗 音乐暂停 暂停播放一下 声音小点儿 小声点儿 麻烦小声一点
    能小声一点吗 帮我放首周杰伦的歌可以吗 放点音乐好吗 放点音乐好不好 来点音乐吧
    听首歌吧 播放一下新闻
""".split()

# For the model: questions that mention a device, a control word, music
# or the weather.
ABOUT_THINGS = """
    空调调到多少度最省电 夏天空调开多少度 打开的牛奶能放多久
    把火关了以后还要焖多久 调小火以后煮几分钟 关上窗户睡觉会不会缺氧
    闹钟是谁发明的 为什么闹钟会响 倒计时是什么意思 温度计打碎了怎么办
    声音调大会不会吵到邻居 耳机音量开多大不伤耳朵 电视看多久要休息一下
    灯泡是谁发明的 为什么开灯以后屋里就亮了 电视机是怎么工作的
    音乐家贝多芬是哪国人 周杰伦是哪里人 你觉得周杰伦哪首歌最好听
    周杰伦有哪些代表作 小猪佩奇有几个家人 开灯和关灯哪个费电
    开着灯睡觉对眼睛好不好 灯为什么会亮 空调病是怎么回事 电视剧甄嬛传讲的是什么
    窗帘用什么颜色好 音箱是怎么发出声音的 你的声音真好听 大声读书好不好
    停电了怎么办 停车场在哪里 今天下雨了在家玩什么好 为什么今天天气预报又不准
    提醒我一下刚才说到哪了 作业写完了可以看电视吗 我可以看电视吗 妈妈说不能开电视
    烤红薯要把烤箱调到多少度 开车去北京要多久 开学第一天要准备什么
    开会迟到了怎么办 关于恐龙你知道多少
""".split()
ABOUT_THINGS += [
    "how do I turn on the heater",
    "why do we turn the lights off at night",
]

# For the model.
COOKING = """
    西红柿炒鸡蛋怎么做 红烧排骨要炖多久 鸡蛋要煮几分钟 放两勺酱油够不够
    放点葱花行不行 先放油还是先放菜 晚饭吃什么好 冰箱里有鸡蛋和西红柿能做什么菜
    蛋糕要烤多久 牛排煎几分钟 米饭水放多了怎么办 汤太咸了怎么办
""".split()

# For the model.
CHILDREN_AND_SMALL_TALK = """
    恐龙是怎么灭绝的 二加三等于几 月亮离地球有多远 七乘以八等于多少
    床前明月光的下一句是什么 静夜思是谁写的 苹果用英语怎么说 帮我出十道加法题
    长颈鹿为什么脖子那么长 太阳为什么是热的 北极熊冷不冷 讲一个白雪公主的故事
    给我讲讲恐龙 你知道奥特曼吗 陪我玩游戏 我今天在学校被老师表扬了 我不想写作业
    给我出个脑筋急转弯 现在是几点 今天是几月几号 明天是什么节日
    这首诗表达了什么感情 这道题怎么做 这个字怎么读 这个词是什么意思
    帮我检查一下这道题 三角形的面积怎么算 圆周率是多少 一年有多少天
    地球为什么是圆的 你几岁了 你喜欢我吗 我好无聊 我今天心情不好
    小孩发烧三十八度五怎么办 宝宝晚上不睡觉怎么办 帮我想一个宝宝的小名
    给我讲讲三国演义 讲个睡前故事吧 说个绕口令 背一下乘法口诀 我想学英语
    教我一句英语 把大象放进冰箱要几步 放风筝要注意什么 放屁是怎么回事 放寒假了
    帮我听写生字 听写第三课的词语 听我背课文 来一个脑筋急转弯 来个谜语 来首古诗
    给我来一首李白的诗 帮我放松一下 继续刚才的故事 接着讲刚才的故事 后来呢
    还有呢 再背一首 换一首诗 下一题 上一题的答案是多少 跳过这道题 重新说一遍
    我没听清再说一次 说慢一点 我想听一个笑话 我想听关于恐龙的知识 3加5等于几
    讲故事 给我讲故事
""".split()
CHILDREN_AND_SMALL_TALK += [
    "how do you say apple in Chinese",
    "tell me about dinosaurs",
    "can you help me with my homework",
    "what time is it",
    "I want to play a game",
    "play hide and seek with me",
]

# For the model; written after the fourth round's patterns.
LATER_FOR_THE_MODEL = """
    窗帘用什么材质好 扫地机器人哪个牌子好 空调制冷模式和除湿模式有什么区别
    灯太亮了对眼睛不好吧 我把灯关了 我已经把空调关了 关机键在哪里 来首诗
    给我来首宋词 我想听个笑话 放点盐就行了吧 放两个鸡蛋可以吗 煮面要放多少水
    为什么明天会降温 今天这么热怎么办 闹钟的英文怎么说 提醒我一下明天要干什么
    倒计时牌是谁设计的 别说了这句话用英语怎么说 停下来休息一会儿好不好
    安静的夜晚适合做什么 不听了以后会怎样 小声说话是什么意思 换首诗 收藏夹在哪里
    跳到第三章讲了什么 睡觉前要把电视关了吗 出门要关空调吗 要不要把窗帘拉上
    该不该把灯关了 窗帘拉上以后屋里太暗怎么办 扫地机器人会不会吵 空调开到几度合适
    风扇摇头是什么原理 把牛奶放冰箱里 我把作业写完了 太吵了睡不着怎么办
    太大声会不会伤耳朵 再大一点的房子多少钱 换首诗来背 接着刚才的故事讲 继续讲
    后退一步海阔天空是什么意思 单曲循环是什么意思 明天穿什么去面试
    今天空气不好能跑步吗
""".split()

NATIVE = (
    TITLES_AND_POLITE_COMMANDS
    + WHAT_IS_PLAYING
    + MORE_FOR_THE_SPEAKER
    + HELD_OUT_FOR_THE_SPEAKER
    + DEVICES
    + MUSIC_AND_STORIES
    + ALARMS
    + WEATHER
    + LATER_FOR_THE_SPEAKER
)
MODEL = (
    COOKING_AND_SMALL_TALK
    + MORE_FOR_THE_MODEL
    + HELD_OUT_FOR_THE_MODEL
    + ABOUT_THINGS
    + COOKING
    + CHILDREN_AND_SMALL_TALK
    + LATER_FOR_THE_MODEL
)
