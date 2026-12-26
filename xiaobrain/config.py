"""Settings for xiaobrain.

Precedence, lowest to highest: dataclass defaults, YAML/JSON config file,
environment variables, explicit overrides (CLI flags). Environment variables are
read when ``Settings.load`` runs, never at import time.
"""

from __future__ import annotations

import codecs
import json
import math
import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from urllib.parse import urlsplit
import yaml

PROVIDERS = ("claude", "openai")
MODES = ("all", "keyword")
TTS_ROUTES = ("auto", "ubus", "command")
WAKE_ROUTES = ("auto", "action", "command")

DEFAULT_MODELS = {"claude": "claude-opus-5-6", "openai": "gpt-6.3-astra"}
DEFAULT_NAMES = {"claude": "Claude", "openai": "ChatGPT"}

# Things the speaker's own assistant does better than an LLM that cannot touch
# the home: device control, media transport, volume, alarms, timers, weather.
_APPLIANCE = "灯|空调|电视|风扇|窗帘|加湿器|净化器|扫地机|热水器|插座|暖气|地暖|音箱|浴霸|新风(?!格)|晾衣架|电热毯|纱帘|摄像头"
_WHEN = "今天|明天|后天|大后天|现在|今晚|明早|这周|本周|下周|周末|外面"
_MEDIA = (
    "的歌|的音乐|的专辑|歌曲|音乐|歌|京剧|越剧|豫剧|黄梅戏|爵士乐?|摇滚|小星星|相声|评书|广播|电台|儿歌|白噪音|故事|戏曲|新闻|"
    "新闻联播|摇篮曲|钢琴曲|小夜曲|催眠曲"
)
_NUMBER = r"[\d一二两三四五六七八九十百半]"
#: What the assistant performs on request. Asked for one of these, the model
#: tells it, also when the built-in assistant answers with a recording.
PIECES = "笑话|故事|诗|古诗|唐诗|宋词|谜语|绕口令|顺口溜|对联|童话|寓言|段子|冷知识|脑筋急转弯"
#: Without the story: "来个故事" is played by the speaker, and so is one more.
_RECITED = "笑话|诗|古诗|唐诗|宋词|谜语|绕口令|顺口溜|对联|段子|冷知识|脑筋急转弯"
_KINDLY = (
    "(请|麻烦|你|帮我|给我们|给我|跟我|和我|给大家|给宝宝|给孩子|能不能|可不可以|"
    "可以|能|我想听你|我要听你|想听你|再)*"
)
#: A request to the assistant to tell, explain or write something, by its
#: shape: a verb of speaking with a measure word or with something to tell
#: ("讲个故事", "再讲一个", "背古诗", "说说你的看法"), not just the character
#: (a song is called "说好不哭"). Titles are full of question words, so those
#: are not part of it ("十万个为什么", "What a wonderful world").
TELLING = (
    rf"^{_KINDLY}(讲|说|聊|谈|念|背|读)(一)?(个|段|首|点|些|下|讲|说|聊|谈|读|念)"
    # Not 读: "读唐诗" is a children's song.
    rf"|^{_KINDLY}(讲|说|念|背|朗诵|编)(一?[个首段篇则])?.{{0,6}}({PIECES})"
    rf"|^{_KINDLY}(来|出|猜|(我想|我要|想)听)(一?[个首段篇则点])?(?<!来).{{0,6}}({_RECITED})(吧|吗)?$"
    r"|^(请|麻烦|你|帮我|给我)*(写|编|作)(一)?(首|篇|个|段|封|句)"
    r"|告诉我|解释|介绍一?下|翻译|帮我(想|写|算|查|分析|总结)"
    # A book or a film, not music: "每日推荐" and "推荐几首歌" are played.
    rf"|^{_KINDLY}推荐(?!.{{0,8}}(歌|音乐|曲|电台))"
    r"|^(please )?(tell me (a|an|the|about|some|something)|explain|describe|"
    r"translate|write)\b"
)
#: A request for a piece, and nothing else: what opens the time in which
#: "下一首" means one more from the model. "告诉我三加五等于几" is not one.
PIECE_REQUEST = (
    rf"^{_KINDLY}(讲|说|念|背|读|朗诵|编|写|出|猜|来|换|(我想|我要|想)听)"
    rf"(一?[个首段篇则点下])?.{{0,12}}({PIECES})(吧|吗|听听)?$"
    rf"|^{_KINDLY}(讲|说|念|背|读|编|写)(一)?(个|段|首|篇|则)"
    rf"|^{_KINDLY}(背|念|朗诵)(一下)?.{{1,8}}$"
    r"|^(please )?(tell me|write|give me) (a|an|another|some)\b"
)
#: "Another one", "the next one", "go on": said right after the model told
#: something on request, they ask it for more, whatever they would mean while
#: music plays. The whole utterance, so that "下一个故事" is not one.
FOLLOW_UP = (
    r"^(再|又|还)?(来|讲|说|背|念|读|要|听|换|下|上)(一)?(个|首|段|曲|篇|则)(别的)?(吧|呗)?$"
    rf"|^(再来|再要|再听|换|下|继续讲|接着讲|继续说|接着说)(一)?(个|首|段|篇|则)?({PIECES})(吧|呗)?$"
    r"|^(继续|接着|继续讲|继续说|接着讲|接着说|然后呢|还有吗|还有呢|再来|换首别的)(吧|呗)?$"
)
# A command does not ask about something. "关灯" is one, "关灯玩手机伤眼睛吗"
# and "空调的工作原理是什么" are for the model, so the open-ended command
# patterns give way when one of these appears.
_ABOUT = "呢|什么|怎么|怎样|如何|为何|好处|坏处|原理|历史|区别|意思|发明|哪(?!吒)|谁"
# How much, how long, whether or not: what a question about cooking or about
# a setting is made of ("把火关了以后还要焖多久", "空调开多少度最省电").
_HOW_MUCH = (
    "多少|多久|多大|多高|多长|多远|会不会|是不是|有没有|够不够|对不对|要不要|该不该|"
    # As the last words only: "过几分钟把灯关了" and "把这几个灯都关了" are commands.
    # Nor "二十几度", which is a setting and not a question.
    "(?<![十百千])几(?:分钟|个小时|小时|度|天|勺|次|步)$|(?:合适|最好|比较好)$|"
    # Not as the closing tag of a polite command ("把灯打开好不好").
    "(?:好不好|行不行)(?!$)"
)
# "我把火关了" reports something; it does not ask for it.
# Nor does what someone feels about it ("关上灯我害怕").
_TOLD = "(?!我(?:把|已经|刚|先|就))(?!.*我(?:很|好|真|就|有点)?(?:害怕|怕|生气|难过))"
# "讲个关于闹钟的故事", "写一首关于灯的诗": what it is about does not matter.
_NO_PIECE = (
    rf"(?!{_KINDLY}(?:讲|说|念|背|朗诵|编|写).{{0,16}}(?:{PIECES})(?:吧|吗|听听)?$)"
    rf"(?!{_KINDLY}(?:写|编)一?(?:首|篇|封))"
)
_COMMAND = rf"^(?!.*(?:吗|{_ABOUT}|{_HOW_MUCH})){_TOLD}{_NO_PIECE}"
# A polite request is still a command ("能把灯关了吗", "帮我关一下灯好吗"), and
# only the speaker knows whether something is on ("灯关了吗"). The patterns
# that allow the 吗 match the whole utterance and take no clause before the
# device, so a question that merely contains a command ("关掉空调会更省电吗",
# "睡觉前要把空调关了吗") does not pass.
_REQUEST = rf"^(?!.*(?:{_ABOUT}|{_HOW_MUCH})){_TOLD}"
_POLITE = r"(?:(?:你)?(?:能不能|可不可以|能|可以)|麻烦(?:你)?|请(?:你)?|我要|我想)?(?:帮我|给我|帮忙)?"
_TAG = r"(?:好吗|可以吗|行吗|好不好|行不行|吗|吧)?"
# A few characters may precede the device, such as a room or a time ("十分钟后
# 把空调关了好吗"); 要 or 该 there makes it a question about what to do.
_WHERE = "[^要该]{0,6}"
_SWITCH = "打开|关闭|关掉|关上|关了|开启|启动|开开|开一下|关一下|开(?!心)|关(?!心|于|系|注|键)"
# What follows a play verb is a title, and titles are full of question words
# ("十万个为什么", "历史故事", "你还要我怎样"): only a plain question gives way.
_PLAY = r"^(?!.*(?:呢|什么|怎么|如何|为何|哪(?!吒)|谁|(?<!好)(?<!可以)(?<!行)吗))"
_PLEASE = "(好吗|可以吗|行吗|好不好|行不行|吧)?"
# The loose "放…" patterns give way to more, because that is also what is
# said at the stove: quantities, choices and what goes into the pan
# ("放多少盐", "放葱还是放蒜", "放两勺酱油够不够").
_FOOD = "盐|糖|醋|酱油|葱|姜|蒜|辣椒|胡椒|味精|鸡精|淀粉|料酒|蚝油|生抽|老抽"
_PUT = rf"^(?!.*(?:吗|{_ABOUT}|{_HOW_MUCH}|几|还是|行不行|{_FOOD}))"
# A forecast is asked for; why it rains, or what to do when it does, is not.
_FORECAST = (
    "^"
    + _NO_PIECE
    + r"^(?!.*(?:为什么|为何|怎么办|是怎么|什么好|做什么|干什么|玩什么|不准|的话|去哪|注意))"
)
DEFAULT_NATIVE_PATTERNS = (
    # Devices: a control verb with something to control.
    rf"{_COMMAND}(请|帮我|麻烦|给我)?(打开(?!心|思路|眼界)|关闭|关掉|关上|开启|启动|开一下|关一下)",
    rf"{_COMMAND}.*把.{{1,10}}(打开|关掉|关上|关了|关闭|开开|调高|调低|调到|调成|调亮|调暗)",
    rf"{_REQUEST}{_POLITE}({_SWITCH})(一下|下|个)?{_WHERE}({_APPLIANCE}){_TAG}$",
    rf"{_REQUEST}{_POLITE}把?{_WHERE}({_APPLIANCE})(给我)?({_SWITCH})(一下)?{_TAG}$",
    rf"{_REQUEST}{_POLITE}把?{_WHERE}({_APPLIANCE}|音量|声音|温度|亮度).{{0,3}}(调|开)?(高|低|亮|暗|大|小|响|轻)一?(点|些)儿?{_TAG}$",
    rf"{_REQUEST}{_POLITE}把?{_WHERE}({_APPLIANCE}).{{0,3}}(大声|小声|静音|大点声|小点声)(一)?(点|些)?{_TAG}$",
    # Is it on? Not "should it be": "睡觉前要把空调关了吗" asks for advice.
    rf"{_REQUEST}(?!.*(?:要|该|得把|必须)).{{0,8}}({_APPLIANCE})(是不是)?还?(开|关)(上|好|掉)?(着|了)(吗|没|没有)?$",
    rf"{_COMMAND}.*({_APPLIANCE}).{{0,8}}(打开|开一下|关掉|关上|关了|关闭|关一下|调到|调高|调低|调成|度$)",
    rf"{_COMMAND}.*({_APPLIANCE}).{{0,6}}(开到|切到|切换到|换到|设为|设成|模式|档|摇头|除湿|制冷|制热|送风)",
    rf"{_COMMAND}(把)?(亮度|温度|风速)(调到|调成|调为|设为|设成|开到).{{1,8}}$",
    r"^(把)?(全部|所有|全都|都)(的)?(灯|设备|电器)?(都)?(打开|关掉|关闭|关了|关上)(吧)?$",
    rf"{_REQUEST}.{{0,6}}({_APPLIANCE}).{{0,2}}太(亮|暗|冷|热|吵)了(吧)?$",
    rf"{_COMMAND}.*(调高|调低|调亮|调暗|调大|调小|亮一点|暗一点)",
    rf"{_COMMAND}.*(分钟|小时|点|点钟|点半)(之)?后?.{{0,3}}(开|关|打开|关闭|关掉).{{0,6}}({_APPLIANCE})",
    # Curtains and robot vacuums have verbs of their own.
    rf"{_REQUEST}{_POLITE}(把)?[^要该]{{0,4}}窗帘.{{0,2}}(拉上|拉开|合上|拉起来|升起来|降下来|打开|关上|开|关)(一半|一点|一些)?{_TAG}$",
    rf"{_REQUEST}{_POLITE}(拉上|拉开|合上).{{0,4}}窗帘{_TAG}$",
    rf"{_REQUEST}.{{0,3}}(扫地机|拖地机|机器人).{{0,4}}(开始|停止|停下|暂停|继续|回去|回家|回充|充电|打扫|清扫|扫地|拖地)",
    r"^(开始|停止|暂停|继续)(扫地|拖地|清扫|打扫)(吧)?$",
    r"^(请)?(关机|重启)(吧)?$",
    r"^(请|帮我)?(拉|升起|降下)(一下)?(窗帘|纱帘|晾衣架)(吧)?$",
    r"^((我要?)?(睡觉|出门|睡)了?|晚安)(关灯|把灯关了)(吧)?$",
    r"^(全屋|全家)(关灯|开灯)(吧)?$",
    r"^(请|帮我)?(连接|断开|退出|进入)(蓝牙|.{1,4}模式)(吧)?$",
    r"^把?(窗帘|纱帘|晾衣架)(拉开|拉上|升上去|升起来|降下来|放下来)(一?点)?(吧)?$",
    r"^(让|叫)?(扫地机(器人)?)?(去|开始)?扫(一下)?(客厅|厨房|卧室|餐厅|书房|阳台|全屋|地)(吧)?$",
    r"^.{0,4}(灯|空调|电视|风扇)(不用|可以)(开|关)了$",
    rf"^把?.{{0,2}}(烤箱|热水器)(预热|加热)?(到|调到){_NUMBER}+度(吧)?$",
    # Only the home knows its doors and rooms.
    r"^(查一下|看看)?(大|房|家|前|后)?门(锁好?|关好?)(了)?(吗|没有?)$",
    r"^(查一下|看看)?(大)?门锁(的)?状态$",
    r"^(现在)?(室内|屋里|屋子里|家里|客厅|卧室|房间)(里)?(的)?(温度|湿度)?(现在)?(是)?(多少)(度)?$",
    # The phone.
    r"^(打(电话)?给|呼叫)(我)?(妈妈?|爸爸?|爷爷|奶奶|外公|外婆|姥姥|姥爷|老公|老婆|哥哥|姐姐|弟弟|妹妹)$",
    r"^给(我)?.{1,4}打个?电话$",
    r"^(帮我)?(找一?下|找找|找)(我的?)?手机$|^我的?手机在哪(里|儿)?$",
    # Volume.
    rf"{_COMMAND}.*(音量|声音).{{0,4}}(大|小|高|低|调|百分)",
    rf"^把?(音量|声音)(调到|调成|调|开到|到|加|减|增加|减少)?(百分之)?{_NUMBER}+吧?$",
    r"^把?(音量|声音)(加|减|增|降)(大|小|高|低)?一?(点|些|格|档)?儿?吧?$",
    rf"^{_POLITE}(你)?再?(大声|小声|大点声|小点声|声音大|声音小)(一)?(点|些)?儿?(说话|说|讲)?{_TAG}$",
    rf"^(静音|取消静音)(模式)?{_TAG}$",
    r"^(声音|音量)?再?调?(大|小|响|轻)一?(点|些)儿?声?吧?$",
    r"^((声音|音量)太(大|小|响|吵|高|低)|太(大声|小声|吵|响))了吧?$",
    # Music and other media: asking for something to be played.
    rf"{_PLAY}(请|麻烦)?(你)?(帮我|给[^放播听]{{1,3}})?(播放|播报|放|听(?!说|到|见|懂|过|了|着|完|不|得)|来(?=[一几]?(首|点|个|段|些|曲))|唱)([一几]?(首|点|个|下|些|段|遍|曲))?.{{0,12}}({_MEDIA}){_PLEASE}$",
    r"^(今天|最近|现在)?有(什么|啥)新闻$",
    # A poem is recited by the model: "来首古诗" is not a song.
    r"^(请|麻烦)?(帮我|给[^放播]{1,3})?(播放(?!器|量|列表|记录|用.{1,3}怎么)|(放|来|唱)一?(首|曲)(?!.{0,8}(诗|词)$))",
    # Not 来点 or 来个 without a word for what: "来个笑话" and "来点建议" are
    # requests to the assistant.
    rf"{_PUT}(请|帮我|给我)?(放(一?(点|个|些|段)|一下)|唱一?个)",
    rf"{_PUT}(请|帮我|给我)?放(?!假|下|弃|心|松|学|手|大|过|开|在|到|进|出|慢|任|多|这|那|冰|寒|暑|屁|风筝|鞭炮|烟花).{{1,8}}$",
    r"^(?!.*(吗|呢)$)(?!.*(笑话|谜语|脑筋急转弯|绕口令|知识|道理|看法|想法)$)(我想听|我要听|想听)(?!听|你|他|她|大家|一下|说|到|见|懂|不|关于|详细|更多|完整|实话|真话|具体|一个建议|建议|意见|答案|原因|解释|重点|结论).{1,12}$",
    rf"^随便(播放|放|播|(来|唱|听)(一?(首|点|个|段|些))?.{{0,12}}({_MEDIA})$)",
    # Controlling what is playing, or whoever is talking.
    r"^(请)?(好了|行了)?(你)?(先)?(暂停|停止|停一停|停一下|停下来|停下|停|别说了|别说话|别讲了|别念了|别放了|别唱了|别播了|别吵了|不听了|不要说了|不要放了|不要唱了|不要播了|不用说了|闭嘴|安静点|安静一点|安静)(一下)?(播放)?(音乐|歌曲|歌)?(吧|了|一下)?$",
    r"^可以停了$",
    r"^(暂停|换一首|下一首|关灯|开灯){2,3}$",
    r"^(播|放|听)完(这|这一|当前这?)(首|个|集|章|段)(歌|故事)?就?(关|关掉|关闭|停|停止|暂停)(吧|了)?$",
    r"^(再听|重新放|重新播|重新听)一遍$",
    r"^(往[前后]|向[前后])?(快进|快退|倒回去?)(一?点|一下|一会儿?)?$",
    rf"^往[前后]快[进退]到?{_NUMBER}+(秒|分钟?)$",
    rf"^{_NUMBER}{{1,2}}(点{_NUMBER}{{1,2}})?倍速(播放)?$",
    r"^(停(停)+|(不要|别)再?(放|唱|说|响|播|念|讲)(歌)?了|我?不想听了)(吧)?$",
    r"^(音乐|歌|歌曲)停一?下(吧)?$",
    r"^别(放|唱|说|吵|念|讲)了.{1,6}$",
    r"^把?(音乐|歌|歌曲|广播|电台|故事)(给我)?(关掉|关了|关闭|停了|停掉|停|暂停)(吧)?$",
    r"^(继续|接着|恢复)(播放|放|播|听|唱)(刚才的|刚才那首|之前的)?(音乐|歌曲|歌|故事)?(吧|了|一下)?$",
    # With 首, 曲, 集 and 章 only: 下一个, 再来一个, 换一个 and 换个故事 are
    # just as natural after a joke or a story the model told, and there they
    # must reach the model. While something plays, `native_action` tells.
    r"^(播放|放|听|跳到|切到|换到|换)?(下|上)一(首|曲|集|章)(歌|歌曲|音乐)?(吧)?$",
    r"^(换(一)?(首|曲)(歌|歌曲)?|换(一)?个(歌|台|电台|频道)|换歌|换台|换首别的|切歌|再来一(首|曲))(吧)?$",
    r"^换(一)?首.{1,10}的(歌)?(吧)?$",
    r"^(这首|这个|这歌).{0,6}(换一?(首|个)|下一首|切歌)(吧)?$",
    r"^(单曲循环|循环播放|列表循环|随机播放|顺序播放)(这首歌|这首|这个)?(吧)?$",
    r"^(收藏|取消收藏)(这首|这个|这)?(歌|歌曲|音乐|曲子)?$",
    rf"^(跳过|快进|快退|后退|倒退)(这首|这首歌|这一首|这个|这集|这一集|片头|片尾|广告|到?{_NUMBER}+(秒|秒钟|分钟|分|分半))?(吧|一下)?$",
    r"^(重播|重新播放|从头播放|从头开始播放|从头开始|从头放|再放一遍|再播一遍)(吧|一下)?$",
    r"^(这首歌?再(来|放|播)一遍|再(来|放|播)一遍这首歌?)(吧)?$",
    # Only the speaker knows what it is playing.
    r"^(?=.*(歌|曲|唱))(这|这个|现在放的|现在播放的|正在放的|刚才放的|刚才那首)首?(歌|歌曲|曲子|音乐)?(的名字)?(是|叫)?(什么|谁)(歌|歌曲|音乐|曲子|名字|唱的|的歌|名|来着)?$",
    r"^(这|那|这个|刚才那|刚才放的)首?歌(的歌手|的名字)?(是|叫)(啥|谁|什么)(名字|歌)?$",
    r"^(这|那)是(哪首|啥|什么)歌$",
    r"^现在(播放|放)的是(什么|啥|哪首)(歌)?$",
    # Alarms, timers and reminders. Who invented the alarm clock is a question.
    "^"
    + _NO_PIECE
    + r"^(?!为什么|没有)(?!.*(办法|方法|主意|是谁|谁发明|谁设计|的原理|的历史|的由来|的英文|是什么意思|响了.*怎么办)).*((闹钟|倒计时|计时器|定时器)(?!是什么)|定个时|定时关|定时开|提醒我(?!.{0,12}(什么|哪了?|哪儿|哪里)$)|叫我起床|叫醒我)",
    r"^(请|帮我)?(取消|删除|清空|查看|看看|我有|今天有|明天有)(什么|哪些|几个|所有|全部|今天|明天)?(的)?提醒(吧)?$",
    r"(点|点钟|点半|分|分钟|小时)(以后|之后|后)?(叫我|喊我|提醒)",
    rf"(定时|计时){_NUMBER}",
    r"^(还剩多少时间|(倒计时|计时)(器)?还(剩|有)多(少时间|久))$",
    rf"{_REQUEST}(开始|停止|结束|取消|暂停|继续)(计时|倒计时)",
    rf"{_COMMAND}.*(分钟|小时)(以后|之后|后)(关机|关闭|关掉|停止|暂停|休眠)",
    # Weather, asked as a forecast rather than as a question about how it works.
    r"(天气|空气质量|空气)(怎么样|如何|好不好|好吗|怎样)",
    rf"^{_NO_PIECE}.*天气(预报)?$",
    rf"{_FORECAST}.*({_WHEN}).{{0,8}}(天气|气温|温度|多少度|几度|冷不冷|热不热|下[大小暴]?雨|下[大小暴]?雪|有雨|有雪|有没有雨|有没有雪|带伞|刮风|风大|降温|升温|雾霾|紫外线)",
    rf"^({_WHEN})(出门)?(要|需要|该|适合)?穿(什么|多少)(衣服)?(好|合适)?$",
    rf"^({_WHEN}).{{0,4}}(穿(羽绒服|外套|短袖|棉袄|毛衣|秋裤)|加衣服)(吗)?$",
    r"(会不会|会|要)(下雨|下雪)吗",
    rf"^({_WHEN})?(会|要|还)?(很)?(冷|热|下雨|下雪|有雨|有雪|刮风)(了)?吗$",
    rf"^({_WHEN})?(出门)?(需要|要不要|用不用|要|用)带伞(吗)?$",
    rf"^({_WHEN})(的)?(空气(质量)?|有台风吗|限行(吗|尾号(是)?多少)?|适合洗车吗)$",
    r"^(今天|今日|最新|早间|晚间)(的)?新闻$|^播(一下|点)?新闻$",
    # English.
    r"^(please )?set the (ac|air con(ditioner)?|thermostat|temperature|heating|volume|lights?|brightness) to\b",
    r"^(please )?(open|close) the (curtains?|blinds?)( please)?$",
    r"^(can|could|would|will) you (please )?play\b(?!.*\b(chess|games?|with|cards)\b)",
    r"^what('s| is) the temperature( outside| inside| today)?$",
    r"^what song is (this|that)$",
    r"^(please )?(turn|switch) (it|that) (on|off|up|down)( please)?$",
    r"^(please )?(dim|brighten) the (lights?|lamp)( please)?$",
    r"^(louder|quieter)( please)?$",
    r"^(please )?wake me( up)? (at|in)\b",
    r"^(can|could|would|will) you (please )?(turn|switch) (on|off|up|down)\b",
    r"^(please )?(turn|switch) (on|off|up|down)\b",
    r"^(?!(why|how|what|when|who|where|should|do we|does|did)\b).*\bturn (the|my) .+ (on|off|up|down)\b",
    r"^(the )?(lights?|music|tv|fan) (on|off)$",
    r"^(please )?(pause|stop|resume|skip|mute|unmute)\b",
    r"^(next|previous)( (song|track|one|episode))?$",
    r"^(please )?play\b(?! (is|are|was|means)\b)(?!.*\b(game|with me)\b)",
    r"\bvolume (up|down|to)\b",
    r"^(please )?(set|start|cancel|snooze) .*\b(alarm|timer|reminder)\b",
    r"^(please )?remind me\b",
    r"^(what's|what is|how's|how is) the weather\b",
    r"\bweather (like|today|tomorrow|tonight|this|for|in)\b",
    r"^(will|is) it (going to )?(rain|snow)",
)

#: Settings that are never shown or logged.
SECRET_SETTINGS = ("password", "api_key", "admin_token")
#: The shortest admin token accepted.
MIN_ADMIN_TOKEN = 8
#: Settings kept exactly as typed; every other text setting loses the spaces
#: and line breaks around it, which a pasted key or name easily brings along.
_AS_TYPED = ("password", "persona")
#: The smallest value that makes sense for each whole-number setting.
_AT_LEAST = {
    "max_tokens": 1,
    "history_messages": 1,
    "max_memories": 0,
    "recent_summaries": 0,
    "document_token_budget": 0,
}

# Mapped from a short environment variable name to a field, in addition to the
# generic XIAOBRAIN_<FIELD> form.
ENV_ALIASES = {
    "MI_USER": "account",
    "MI_PASS": "password",
    "MI_DID": "mi_did",
}

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
#: Words that are no admin token: switches, and other ways to write "none".
_NO_TOKEN = (
    _TRUE
    | _FALSE
    | {"enabled", "enable", "disabled", "disable", "none", "null", "inactive"}
)


@dataclass
class Settings:
    # --- Xiaomi account and speaker -------------------------------------
    account: str = ""
    password: str = ""
    #: Where the Xiaomi login token is kept. Defaults to ``<data_dir>/mi.token``.
    token_path: str = ""
    #: Speaker model, for example ``LX06``. Detected when the account has one speaker.
    hardware: str = ""
    #: MIoT device id, used to pick one speaker and for wake-up commands.
    mi_did: str = ""
    #: Pick the speaker by (part of) its name in the Mi Home app.
    device_name: str = ""
    #: How to make the speaker talk: ``ubus``, ``command`` (MIoT), or ``auto``.
    tts_via: str = "auto"
    #: How the microphone is re-opened: auto, action (the wake-up action of the
    #: model) or command (the wake word, run as if it had been said).
    wake_via: str = "auto"
    poll_interval: float = 0.5
    wake_word: str = "小爱同学"

    # --- model ----------------------------------------------------------
    provider: str = "claude"
    model: str = ""
    #: Left empty, the provider SDK resolves credentials from its own environment
    #: variables (``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY``).
    api_key: str = ""
    api_base: str = ""
    #: Reasoning effort. ``None`` means the provider default chosen in ``__post_init__``.
    effort: str | None = None
    max_tokens: int = 8000
    #: Seconds to wait for the first words of a reply before apologising.
    reply_timeout: float = 30.0
    #: Model used for memory consolidation. Defaults to ``model``.
    memory_model: str = ""
    #: Ask the API to retry a declined request on another model (Claude only).
    fallbacks: bool = True
    #: The name the assistant uses for itself when it speaks.
    assistant_name: str = ""
    #: Extra instructions appended to the built-in voice-assistant prompt.
    persona: str = ""
    #: IANA time zone for the timestamps shown to the model, e.g. ``Europe/London``.
    timezone: str = ""

    # --- routing --------------------------------------------------------
    #: ``all``: every utterance goes to the model except native commands.
    #: ``keyword``: only utterances that start with one of ``keywords``.
    mode: str = "all"
    keywords: list[str] = field(default_factory=lambda: ["请问", "请", "帮我"])
    native_patterns: list[str] = field(
        default_factory=lambda: list(DEFAULT_NATIVE_PATTERNS)
    )
    #: Re-open the microphone after each answer so follow-ups need no wake word.
    continuous: bool = True
    #: Stop the speaker's own answer as soon as the model takes the question.
    mute_native: bool = True
    #: While nobody is being answered, keep the volume at this level (1 to 100),
    #: so that what the built-in assistant says before it is cut off is hardly
    #: heard. 0 leaves the volume alone.
    idle_volume: int = 0
    #: Leave wording that no pattern knows to the built-in assistant when the
    #: history shows that it started to play something for it.
    native_actions: bool = True

    # --- memory and context ---------------------------------------------
    data_dir: str = "./xiaobrain-data"
    session_idle_minutes: float = 10.0
    #: Messages of the current session replayed to the model. Spoken turns are
    #: short, so this is generous: a conversation rarely loses its beginning.
    history_messages: int = 200
    memory_enabled: bool = True
    max_memories: int = 200
    recent_summaries: int = 5
    #: Upper bound for all uploaded documents together (estimated tokens).
    document_token_budget: int = 150_000

    # --- admin API ------------------------------------------------------
    admin_host: str = "127.0.0.1"
    admin_port: int = 8080
    admin_token: str = ""

    verbose: bool = False

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, str) and item.name not in _AS_TYPED:
                setattr(self, item.name, value.strip())
        if self.provider not in PROVIDERS:
            raise ValueError(
                f"provider must be one of {PROVIDERS}, got {self.provider!r}"
            )
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.tts_via not in TTS_ROUTES:
            raise ValueError(
                f"tts_via must be one of {TTS_ROUTES}, got {self.tts_via!r}"
            )
        if self.wake_via not in WAKE_ROUTES:
            raise ValueError(
                f"wake_via must be one of {WAKE_ROUTES}, got {self.wake_via!r}"
            )
        if not self.model:
            self.model = DEFAULT_MODELS.get(self.provider, "")
        if not self.model:
            raise ValueError(
                f"`model` is required for provider {self.provider!r}; "
                "set it in the config file or XIAOBRAIN_MODEL"
            )
        if self.effort is None:
            # Current Claude models always think; low effort keeps a spoken
            # reply quick. Other providers keep their own default.
            self.effort = "low" if self.provider == "claude" else ""
        elif self.effort.strip().lower() == "default":
            self.effort = ""  # send none: whatever the provider does by itself
        if not self.assistant_name:
            self.assistant_name = DEFAULT_NAMES[self.provider]
        if isinstance(self.keywords, str):
            self.keywords = [self.keywords]
        self.keywords = _keywords(self.keywords)
        if self.mode == "keyword" and not self.keywords:
            raise ValueError("mode `keyword` needs at least one entry in `keywords`")
        if not self.token_path:
            self.token_path = str(Path(self.data_dir) / "mi.token")
        self._validate()

    def _validate(self) -> None:
        """Catch an operator's slip here, with the setting's name, not later."""
        if self.timezone:
            try:
                ZoneInfo(self.timezone)
            except (ZoneInfoNotFoundError, ValueError) as error:
                raise ValueError(
                    f"timezone {self.timezone!r} is not an IANA zone name such as "
                    "Asia/Shanghai or Europe/London"
                ) from error
        for pattern in self.native_patterns:
            try:
                re.compile(pattern)
            except re.error as error:
                raise ValueError(
                    f"native_patterns: {pattern!r} is not a valid regular "
                    f"expression ({error})"
                ) from error
        if not 0 <= self.idle_volume <= 100:
            raise ValueError(f"idle_volume must be 0 to 100, got {self.idle_volume}")
        if not 0 <= self.admin_port <= 65535:
            raise ValueError(f"admin_port must be 0 to 65535, got {self.admin_port}")
        for name in ("reply_timeout", "poll_interval", "session_idle_minutes"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a positive number, got {value}")
        for name, least in _AT_LEAST.items():
            if getattr(self, name) < least:
                raise ValueError(
                    f"{name} must be at least {least}, got {getattr(self, name)}"
                )
        if self.api_base:
            # The value is not repeated: it may carry a user name and password.
            try:
                address = urlsplit(self.api_base)
                usable = address.scheme in ("http", "https") and bool(address.hostname)
                address.port  # a port that is not a number raises
            except ValueError:
                usable = False
            host = address.hostname if usable else ""
            if not usable or re.search(r"[\x00-\x20\x7f]", host + address.scheme):
                usable = False
            if usable and "@" in address.path + address.query + address.fragment:
                raise ValueError(
                    "api_base has an @ after its host. In a user name or "
                    "password, write # as %23, / as %2F, ? as %3F and @ as %40; "
                    "in the path, write @ as %40"
                )
            if not usable or any(char in self.api_base for char in "\t\r\n"):
                raise ValueError(
                    "api_base is not an address the model client can use; it "
                    "looks like https://gateway.example/v1 (with a number for "
                    "the port, if there is one)"
                )
        key = self.api_key
        other = ""
        if key.startswith("sk-ant-"):
            other = "claude"
        elif key.startswith(("sk-proj-", "sk-svcacct-")):
            other = "openai"
        if other and other != self.provider and not self.api_base:
            # A key in a settings file outranks the SDK's own variable, so a
            # provider switched on the command line would send it to the wrong
            # company. Only prefixes that are unmistakable count, and not with
            # `api_base`: a gateway hands out keys of its own.
            raise ValueError(
                f"api_key is a key for {other}, but provider is "
                f"{self.provider!r}; set the matching key or remove `api_key`"
            )

    @property
    def admin_token_problem(self) -> str:
        """Why ``admin_token`` cannot be used as one, or an empty string.

        Not an error at start: a slip here must not take the speaker off line.
        The admin API simply stays off and says why.
        """
        token = self.admin_token
        if token is None or token == "":
            return ""
        if not isinstance(token, str):
            return (
                "admin_token is not text (it reads as a list, a mapping or a "
                "number with a fraction). Put the token in quotes, or leave it "
                "empty to keep the admin page off"
            )
        if not token.strip():
            return ""
        if token.strip().lower() in _NO_TOKEN:
            # `off` meant as a switch would otherwise be the token "off".
            return (
                "admin_token is a word that reads as a switch (such as `off`), "
                "not a token. Leave it empty to keep the admin page off, or set "
                "a long random string"
            )
        if len(token.strip()) < MIN_ADMIN_TOKEN:
            return (
                f"admin_token is shorter than {MIN_ADMIN_TOKEN} characters. It is "
                "all that protects the admin page, and wrong guesses are not "
                "slowed down, so set a long random string"
            )
        return ""

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @property
    def db_path(self) -> Path:
        return self.data_path / "brain.sqlite3"

    @classmethod
    def load(
        cls,
        config_path: str | os.PathLike[str] | None = None,
        overrides: dict[str, Any] | None = None,
        env: dict[str, str] | None = None,
    ) -> Settings:
        env = dict(os.environ) if env is None else env
        types = {f.name: f.type for f in fields(cls)}
        values: dict[str, Any] = {}
        config_path = config_path or env.get("XIAOBRAIN_CONFIG")
        if config_path:
            values.update(cls._read_file(config_path, types))
        for key, name in ENV_ALIASES.items():
            if env.get(key):
                values[name] = env[key]
        for name, kind in types.items():
            raw = env.get(f"XIAOBRAIN_{name.upper()}")
            if raw:  # an empty variable means "not set", as in a settings file
                values[name] = _coerce(name, str(kind), raw)
        for name, value in (overrides or {}).items():
            if value is None:
                continue
            if name not in types:
                raise ValueError(f"unknown setting {name!r}")
            values[name] = value
        return cls(**values)

    @staticmethod
    def _read_file(config_path: str | os.PathLike[str], types: dict[str, Any]) -> dict:
        path = Path(config_path)
        try:
            content = path.read_bytes()
            if path.suffix == ".json":
                data = written = json.loads(content)
            else:
                data = yaml.safe_load(content)
                # The same file once more with every value as the text that
                # was typed. YAML reads `admin_token: 0612` as the number 394
                # and a phone number with its `+` as a plain number; a setting
                # that is text keeps what was written.
                written = yaml.load(content, Loader=yaml.BaseLoader)
        except yaml.YAMLError as error:
            # Not the line itself: it may be the one with the password on it.
            mark = getattr(error, "problem_mark", None)
            where = f" (line {mark.line + 1}, column {mark.column + 1})" if mark else ""
            what = getattr(error, "problem", None) or "it is not valid YAML"
            # YAML quotes what it found, in either kind of quotes and with
            # quotes inside, so nothing from the first one on is passed on.
            what = re.sub(r"""\s*['"].*""", " …", what, flags=re.S)
            raise ValueError(
                f"{path} cannot be read as settings{where}: {what}. A value that "
                "starts with a character such as @ ! * % [ { or contains `: ` "
                "has to be put in quotes"
            ) from None
        except (ValueError, LookupError, AttributeError) as error:
            # What YAML's constructors raise (`!!int abc`) repeats the value.
            what = error
            if path.suffix != ".json":
                what = (
                    "a value is not what its form or its tag promises (a date, a "
                    "number); put text in quotes"
                )
            raise ValueError(f"{path} cannot be read as settings: {what}") from None
        if data is None:
            return {}
        if not isinstance(data, dict) or not isinstance(written, dict):
            raise ValueError(f"{path}: expected a mapping of settings")
        if path.suffix != ".json":
            _no_comment_after_a_secret(path, content)
        unknown = sorted(
            _key_shown(str(key), types) for key in written if key not in types
        )
        if unknown:
            raise ValueError(f"{path}: unknown settings {unknown}")
        values = {}
        for key in written:
            value = data[key]
            if value is None or value == "":
                continue  # a key left empty in the file means "not set here"
            if key == "admin_token":
                # Always the text that was typed, also for `off` or `0` (and
                # JSON's false): what cannot serve as a token keeps the admin
                # page off and says so (`admin_token_problem`), as the same
                # word in the environment does. It never stops the speaker
                # from starting, whatever was written: a list or a mapping is
                # kept as it is, and is no token either.
                typed = written[key]
                if isinstance(typed, bool):
                    typed = str(typed).lower()
                text = typed if isinstance(typed, str) else _text_value(value, typed)
                values[key] = value if text is None else text
                continue
            where = f"{path}: `{key}`"
            shown = key not in (*SECRET_SETTINGS, "api_base")
            values[key] = _from_file(where, str(types[key]), value, written[key], shown)
        return values


def _key_shown(key: str, types: dict[str, Any]) -> str:
    """An unknown key as a message may show it: without a value it swallowed."""
    if re.fullmatch(r"[A-Za-z_-]+", key):
        return key
    head = re.match(r"\w*", key)[0]
    if head in types:
        return f"{head}… (is the space after the colon missing?)"
    return "…"


def _no_comment_after_a_secret(path: Path, content: bytes) -> None:
    """Refuse `password: Summer #2024`: YAML reads that as the password Summer.

    A `#` after a space starts a comment. For a password, a key or a token the
    part that went missing cannot be seen anywhere afterwards, so a comment on
    the same line is refused; it goes on a line of its own.
    """
    root = yaml.compose(content, Loader=yaml.SafeLoader)
    if not isinstance(root, yaml.MappingNode):
        return
    # As PyYAML decodes it. A mark's index counts every character; its column
    # leaves a byte order mark out.
    utf16 = content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    text = content.decode("utf-16" if utf16 else "utf-8")
    if utf16:
        text = "\ufeff" + text
    for key, value in root.value:
        plain = isinstance(value, yaml.ScalarNode) and value.style is None
        if key.value not in SECRET_SETTINGS or not plain:
            continue
        if text[value.start_mark.index :][:1] in ("&", "!"):
            # `password: &Home2024` is an anchor named Home2024 and no
            # password at all; `&a b` is the password b.
            raise ValueError(
                f"{path}: `{key.value}` starts with a character that YAML reads "
                "as a mark of its own, so the value would not be what is "
                "written there; put the value in quotes"
            )
        if not value.value:
            continue
        if re.match(r"[ \t]*#", text[value.end_mark.index :]):
            raise ValueError(
                f"{path}: `{key.value}` has a # after its value, which starts a "
                "comment. If the # is part of the value, put the value in "
                "quotes; if not, move the comment to a line of its own"
            )


def _from_file(
    where: str, kind: str, value: Any, written: Any, shown: bool = True
) -> Any:
    """One value from a settings file, converted for its setting or refused.

    ``value`` is what the file format made of it, ``written`` the text as typed
    (for JSON, the same value again). A password, key or token is not repeated
    in the message (``shown`` false).
    """
    if not shown:
        value_text = written_text = "what is written there"
    else:
        value_text, written_text = repr(value), repr(written)
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if "list" in kind:
        if isinstance(value, str):
            # One text, or (`native_patterns: |`) one item on each line.
            return [line.strip() for line in value.splitlines() if line.strip()]
        typed = value if isinstance(value, list) else [value]
        typed_as = written if isinstance(written, list) else [written]
        items = [_text_value(item, text) for item, text in zip(typed, typed_as)]
        if len(typed) == len(typed_as) and None not in items:
            return items
        raise ValueError(f"{where}: expected text, or a list of texts")
    if isinstance(value, str) and ("bool" in kind or "int" in kind or "float" in kind):
        return _from_text(where, kind, value)  # a quoted `"100"` or `"yes"`
    if "bool" in kind:
        if isinstance(value, bool):
            return value
        raise ValueError(f"{where}: expected true or false, got {written_text}")
    if "int" in kind:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        raise ValueError(f"{where}: expected a whole number, got {written_text}")
    if "float" in kind:
        if is_number:
            return float(value)
        raise ValueError(f"{where}: expected a number, got {written_text}")
    text = _text_value(value, written)
    if text is not None:
        return text
    if isinstance(value, bool):
        # Not guessed: `device_name: yes` is more likely a slip than a name.
        raise ValueError(
            f"{where}: {written_text} reads as true or false; put it in quotes "
            "if it is meant as text, or leave the setting out"
        )
    raise ValueError(
        f"{where}: expected text, got {value_text}. Text that starts with [ or "
        "{ has to be put in quotes"
    )


def _text_value(value: Any, written: Any) -> str | None:
    """A text setting's value, or None when it is not text.

    Something YAML took for a number or a date stays the text that was typed.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, list, dict)) or value is None:
        return None
    if isinstance(written, str):
        return written
    if isinstance(value, int):
        return str(value)  # JSON: an integer has one way to be written
    return None


def _from_text(where: str, kind: str, raw: str) -> Any:
    """Text from a file or the environment, converted for its setting."""
    if "bool" in kind:
        lowered = raw.strip().lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
        raise ValueError(f"{where}: expected true or false, got {raw!r}")
    try:
        if "int" in kind:
            return int(raw.strip())
        if "float" in kind:
            return float(raw.strip())
    except ValueError:
        raise ValueError(f"{where}: expected a number, got {raw!r}") from None
    return raw


def _coerce(name: str, kind: str, raw: str) -> Any:
    """A value from the environment variable of a setting."""
    variable = f"XIAOBRAIN_{name.upper()}"
    if "list" in kind:
        return _coerce_list(name, variable, raw)
    return _from_text(variable, kind, raw)


def _coerce_list(name: str, variable: str, raw: str) -> list[str]:
    """A list from one variable: a JSON array, or one item per line.

    Regular expressions contain commas (``{0,8}``), so nothing is split at
    commas here; `_keywords` does that for ``keywords`` alone.
    """
    text = raw.strip()
    if text.startswith("["):
        # Always a JSON array, never guessed: a mistyped array taken for one
        # item per line would be accepted without a word.
        try:
            items = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{variable}: a value that starts with `[` is read as a JSON "
                f"array, and this is not a valid JSON array ({error}). Put every "
                'item in quotes inside one array, such as ["[开关]灯", "^晚安$"]'
            ) from None
        if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
            raise ValueError(f"{variable}: expected a JSON array of strings")
        return items
    return [line.strip() for line in text.splitlines() if line.strip()]


def _keywords(items: list[str]) -> list[str]:
    """Keywords as they were meant.

    A keyword is a spoken prefix and holds no comma, so a line of several
    (``请问, 请, 帮我``) is taken apart, also at the commas a Chinese keyboard
    types: left whole, ``请问，请，帮我`` would be one keyword that nothing
    ever starts with, and the speaker would answer nothing at all.
    """
    return [
        part.strip()
        for item in items
        for part in re.split("[,，、\r\n]", str(item))
        if part.strip()
    ]
