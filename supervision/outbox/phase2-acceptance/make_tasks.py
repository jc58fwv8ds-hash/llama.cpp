"""Writes four more acceptance tasks (a-01..a-04) in the sample suite's frozen format, plus a copy of its validator."""
import json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent / "suite"
(HERE / "tasks").mkdir(parents=True, exist_ok=True)
PKG = lambda name: f"""// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "{name}",
    targets: [
        .target(name: "{name}"),
        .testTarget(name: "{name}Tests", dependencies: ["{name}"])
    ]
)
"""

def test(target, body):
    return f"import Testing\n@testable import {target}\n\n{body.strip()}\n"

tasks = []

# a-01 bugfix: reading a command-line count (the ArraySlice / program-name slip seen in the app test)
args_before = """/// コマンドラインの引数から、表示する件数を読む。
/// `arguments` は CommandLine.arguments と同じ形(先頭はプログラム名)。
public enum CountArgument {
    /// 1以上の整数なら その数、そうでなければ nil(使い方を出す)。
    public static func parse(_ arguments: [String]) -> Int? {
        guard let n = Int(arguments[0]), n > 0 else { return nil }
        return n
    }
}
"""
args_ref = """/// コマンドラインの引数から、表示する件数を読む。
/// `arguments` は CommandLine.arguments と同じ形(先頭はプログラム名)。
public enum CountArgument {
    /// 1以上の整数なら その数、そうでなければ nil(使い方を出す)。
    public static func parse(_ arguments: [String]) -> Int? {
        guard arguments.count >= 2, let n = Int(arguments[1]), n > 0 else { return nil }
        return n
    }
}
"""
args_wrong = args_ref.replace("guard arguments.count >= 2, let n = Int(arguments[1]), n > 0", "guard let n = Int(arguments[1]), n > 0")
tasks.append({
    "id": "a-01", "size": "small", "category": "bugfix", "multiFile": False, "unfamiliar": False,
    "objective": "コマンドラインで `fizzbuzz 15` のように件数を渡しても、いつも使い方が表示されてしまいます。引数の件数をちゃんと読むように直してください。引数がないときや、数でないとき・0以下のときは今までどおり nil を返して使い方を出します。",
    "initialFiles": {"Package.swift": PKG("Counter"), "Sources/Counter/CountArgument.swift": args_before,
                     "Tests/CounterTests/CountArgumentAcceptanceTests.swift": test("Counter", """
@Test func readsTheCount() {
    #expect(CountArgument.parse(["fizzbuzz", "15"]) == 15)
    #expect(CountArgument.parse(["fizzbuzz", "abc"]) == nil)
}""")},
    "protectedTests": ["Tests/CounterTests/CountArgumentAcceptanceTests.swift"], "maxEdits": 2, "maxLines": 6,
    "reference": {"Sources/Counter/CountArgument.swift": args_ref},
    "holdoutTests": {"Tests/CounterTests/CountArgumentHoldoutTests.swift": test("Counter", """
/// 引数なし(プログラム名だけ)でも落ちずに nil。
@Test func noArgument() { #expect(CountArgument.parse(["fizzbuzz"]) == nil) }
/// 0 と負の数は nil。
@Test func zeroAndNegative() {
    #expect(CountArgument.parse(["fizzbuzz", "0"]) == nil)
    #expect(CountArgument.parse(["fizzbuzz", "-3"]) == nil)
}""")},
    "plausibleWrong": {"Sources/Counter/CountArgument.swift": args_wrong},
    "origin": "小さなコマンドラインツール(Local Factory の確認で Qwen4 が誤った箇所に似せたもの)",
    "rationale": "見えるテストは引数のある場合だけ。隠しテストは引数なし(添字の範囲外で落ちないか)と0以下を確かめる。"})

# a-02 feature: minutes and seconds
dur_before = """/// 経過時間の表示。
public enum Elapsed {
    /// 例: 45 -> "45秒"
    public static func text(seconds: Int) -> String {
        "\\(seconds)秒"
    }
}
"""
dur_ref = """/// 経過時間の表示。
public enum Elapsed {
    /// 例: 45 -> "45秒"、90 -> "1分30秒"、120 -> "2分"
    public static func text(seconds: Int) -> String {
        guard seconds >= 60 else { return "\\(seconds)秒" }
        let minutes = seconds / 60, rest = seconds % 60
        return rest == 0 ? "\\(minutes)分" : "\\(minutes)分\\(rest)秒"
    }
}
"""
dur_wrong = """/// 経過時間の表示。
public enum Elapsed {
    /// 例: 45 -> "45秒"、90 -> "1分30秒"
    public static func text(seconds: Int) -> String {
        guard seconds > 60 else { return "\\(seconds)秒" }
        return "\\(seconds / 60)分\\(seconds % 60)秒"
    }
}
"""
tasks.append({
    "id": "a-02", "size": "small", "category": "feature", "multiFile": False, "unfamiliar": False,
    "objective": "経過時間がいつも「200秒」のように秒だけで出て読みにくいです。1分以上は「3分20秒」のように分と秒で出してください。ちょうど何分のときは「2分」のように秒を付けないでください。1分未満は今までどおり「45秒」です。",
    "initialFiles": {"Package.swift": PKG("Timer"), "Sources/Timer/Elapsed.swift": dur_before,
                     "Tests/TimerTests/ElapsedAcceptanceTests.swift": test("Timer", """
@Test func minutesAndSeconds() {
    #expect(Elapsed.text(seconds: 200) == "3分20秒")
    #expect(Elapsed.text(seconds: 45) == "45秒")
}""")},
    "protectedTests": ["Tests/TimerTests/ElapsedAcceptanceTests.swift"], "maxEdits": 2, "maxLines": 8,
    "reference": {"Sources/Timer/Elapsed.swift": dur_ref},
    "holdoutTests": {"Tests/TimerTests/ElapsedHoldoutTests.swift": test("Timer", """
/// ちょうどの分は秒を付けない。
@Test func wholeMinutes() {
    #expect(Elapsed.text(seconds: 60) == "1分")
    #expect(Elapsed.text(seconds: 120) == "2分")
}
/// 境目の手前。
@Test func justUnderAMinute() { #expect(Elapsed.text(seconds: 59) == "59秒") }""")},
    "plausibleWrong": {"Sources/Timer/Elapsed.swift": dur_wrong},
    "origin": "タイマーアプリの表示",
    "rationale": "見えるテストは秒の残る場合と1分未満。隠しテストはちょうどの分(60 は境目、秒を付けない)を確かめる。"})

# a-03 behaviour change, two files: tax rounding down, in integers
price_before = """/// 税込み価格の計算(税率 10%)。
public enum Tax {
    public static let percent = 10

    /// 1円未満は四捨五入。
    public static func included(_ price: Int) -> Int {
        Int((Double(price) * Double(100 + percent) / 100).rounded())
    }
}
"""
price_ref = """/// 税込み価格の計算(税率 10%)。
public enum Tax {
    public static let percent = 10

    /// 1円未満は切り捨て。
    public static func included(_ price: Int) -> Int {
        price * (100 + percent) / 100
    }
}
"""
price_wrong = price_ref
receipt = """/// レシートの合計行。
public enum Receipt {
    public static func totalLine(prices: [Int]) -> String {
        let total = prices.map(Tax.included).reduce(0, +)
        return "合計 \\(total) 円(税込)"
    }
}
"""
receipt_ref = """/// レシートの合計行。
public enum Receipt {
    /// 税は品物ごとではなく、合計に対して1回だけ計算する。
    public static func totalLine(prices: [Int]) -> String {
        let total = prices.reduce(0, +)
        return "合計 \\(Tax.included(total)) 円(税込)"
    }
}
"""
tasks.append({
    "id": "a-03", "size": "medium", "category": "behaviour-change", "multiFile": True, "unfamiliar": True,
    "objective": "お店の決まりが変わりました。税込み価格の1円未満は四捨五入ではなく切り捨てにしてください。また、レシートの合計は、品物ごとに税込みにして足すのではなく、合計の金額に対して1回だけ税を計算する決まりになりました。",
    "initialFiles": {"Package.swift": PKG("Shop"), "Sources/Shop/Tax.swift": price_before, "Sources/Shop/Receipt.swift": receipt,
                     "Tests/ShopTests/TaxAcceptanceTests.swift": test("Shop", """
@Test func roundsDown() {
    #expect(Tax.included(105) == 115)
    #expect(Receipt.totalLine(prices: [105]) == "合計 115 円(税込)")
}""")},
    "protectedTests": ["Tests/ShopTests/TaxAcceptanceTests.swift"], "maxEdits": 4, "maxLines": 10,
    "reference": {"Sources/Shop/Tax.swift": price_ref, "Sources/Shop/Receipt.swift": receipt_ref},
    "holdoutTests": {"Tests/ShopTests/TaxHoldoutTests.swift": test("Shop", """
/// 税は合計に対して1回: 105 + 105 = 210 -> 231(品物ごとだと 115 + 115 = 230)。
@Test func taxOnTheTotal() { #expect(Receipt.totalLine(prices: [105, 105]) == "合計 231 円(税込)") }
@Test func small() { #expect(Tax.included(1) == 1) }""")},
    "plausibleWrong": {"Sources/Shop/Tax.swift": price_wrong},
    "origin": "お店のレジの計算",
    "rationale": "見えるテストは品物1つの切り捨て。隠しテストは品物2つで、合計に対して1回だけ税を計算しているか(Receipt も直したか)を確かめる。"})

# a-04 feature in unfamiliar code: slugs
slug_before = """import Foundation

/// 記事の題名から、URL に使う短い名前(スラッグ)を作る。
public enum Slug {
    /// 英数字は小文字に、空白はハイフンに。例: "Hello World" -> "hello-world"
    public static func make(_ title: String) -> String {
        title.lowercased().replacingOccurrences(of: " ", with: "-")
    }
}
"""
slug_ref = """/// 記事の題名から、URL に使う短い名前(スラッグ)を作る。
public enum Slug {
    /// 英数字は小文字に、それ以外(空白・記号)が続く所はハイフン1つに。先頭と末尾のハイフンは付けない。
    /// 例: "Hello, World!" -> "hello-world"
    public static func make(_ title: String) -> String {
        var out = "", pendingDash = false
        for ch in title.lowercased() {
            if ch.isASCII && (ch.isLetter || ch.isNumber) {
                if pendingDash && !out.isEmpty { out.append("-") }
                out.append(ch); pendingDash = false
            } else {
                pendingDash = true
            }
        }
        return out
    }
}
"""
slug_wrong = """/// 記事の題名から、URL に使う短い名前(スラッグ)を作る。
public enum Slug {
    /// 英数字は小文字に、それ以外はハイフンに。先頭と末尾のハイフンは付けない。
    public static func make(_ title: String) -> String {
        let mapped = title.lowercased().map { ($0.isASCII && ($0.isLetter || $0.isNumber)) ? String($0) : "-" }.joined()
        return mapped.trimmingCharacters(in: CharacterSet(charactersIn: "-"))
    }
}
"""
slug_wrong = "import Foundation\n\n" + slug_wrong
tasks.append({
    "id": "a-04", "size": "small", "category": "feature", "multiFile": False, "unfamiliar": True,
    "objective": "記事のスラッグに記号が残ってしまいます(「Hello World!」が「hello-world!」になる)。英数字以外の空白や記号はハイフンにして、ハイフンが続くときは1つにまとめ、先頭と末尾にはハイフンを付けないでください。",
    "initialFiles": {"Package.swift": PKG("Blog"), "Sources/Blog/Slug.swift": slug_before,
                     "Tests/BlogTests/SlugAcceptanceTests.swift": test("Blog", """
@Test func dropsSymbols() {
    #expect(Slug.make("Hello World!") == "hello-world")
    #expect(Slug.make("Swift 6") == "swift-6")
}""")},
    "protectedTests": ["Tests/BlogTests/SlugAcceptanceTests.swift"], "maxEdits": 3, "maxLines": 20,
    "reference": {"Sources/Blog/Slug.swift": slug_ref},
    "holdoutTests": {"Tests/BlogTests/SlugHoldoutTests.swift": test("Blog", """
/// 続く記号と空白は1つのハイフン。
@Test func runsCollapse() {
    #expect(Slug.make("Hello,  World!") == "hello-world")
    #expect(Slug.make("--a--b--") == "a-b")
}
@Test func empty() { #expect(Slug.make("") == "") }""")},
    "plausibleWrong": {"Sources/Blog/Slug.swift": slug_wrong},
    "origin": "ブログの記事 URL",
    "rationale": "見えるテストは記号1つと空白1つ。隠しテストは続く記号(まとめるか)と空文字を確かめる。"})

for t in tasks:
    (HERE / "tasks" / f"{t['id']}.json").write_text(json.dumps(t, ensure_ascii=False, indent=1), encoding="utf-8")
src = (Path.home() / "Tools/local-factory-for-mac/eval/sample-suite/validate_suite.py").read_text()
(HERE / "validate_suite.py").write_text(src.replace('glob("s-*.json")', 'glob("a-*.json")'))
print("wrote", [t["id"] for t in tasks])
