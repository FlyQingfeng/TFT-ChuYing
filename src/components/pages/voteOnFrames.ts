import type {NativeTestResult} from '../../../src-backend/native-test/types';

/** Keep the final frame untouched for annotation. Only fill uncertain readings with matching history. */
export function voteOnFrames(history: NativeTestResult[], latest: NativeTestResult): NativeTestResult {
    if (history.length !== 2 || latest.fullState?.phase?.value === 'combat') return latest;
    if (history.some(frame => frame.fullState?.round?.value !== latest.fullState?.round?.value ||
        frame.fullState?.phase?.value !== latest.fullState?.phase?.value)) return latest;

    const detections = latest.detections.map(d => {
        const slot = d.slot;
        if (!slot) return d;
        const previous = history.map(frame => frame.detections.find(item => item.slot === slot));
        const [a,b] = previous.map(item => item?.heroes[0]);
        if (!a || !b || a.key !== b.key || Math.min(a.score,b.score) < 0.75) return d;
        const candidate = d.heroes.slice(0,3).find(h => h.key === a.key);
        if (!candidate || (!d.uncertain && d.heroes[0]?.key !== a.key)) return d;
        const tier = (frame: NativeTestResult) => (frame.board[slot] ?? frame.bench[slot])?.star?.value;
        const star = tier(history[0]);
        return {...d, consensus: {
            hero: d.uncertain ? candidate : undefined,
            star: !tier(latest) && star && star === tier(history[1]) ? star : undefined,
        }};
    });
    return {...latest,detections};
}
