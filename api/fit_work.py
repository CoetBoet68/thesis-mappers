"""Train the lightweight operation selector. Run offline with scikit-learn."""
import json
from pathlib import Path
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from app.services.work import features

examples = {
    'recent_work': [
        'what work have i done lately', 'what did i work on recently', 'what have i made lately',
        'recent work by me', 'my recent changes', 'a recap of what i worked on',
        'what have i been working on', 'recent contributions i made', 'my latest activity',
        'what changes have i made recently', 'what have i accomplished recently',
        'what did i get done lately', 'my work over the last two weeks', 'my latest work',
        'what have i finished lately', 'my recent progress', 'what work did i do',
        'what have i been up to recently', 'work i have made', 'my recent Jira activity',
        'my recent pull requests', 'what work have i completed', 'what have i done recently',
    ],
    'remaining_work': [
        'what tasks have i got left', 'what have i got left to do', 'which tasks do i still have',
        'what is still on my plate', 'my outstanding tickets', 'what work is left for me',
        'my unfinished work', 'what tasks do i have remaining', 'which of my tasks are left',
        'what else do i need to do', 'my pending tasks', 'my todo list', 'what do i have left',
        'tasks i still need to complete', 'my open issues', 'my pending Jira tasks',
        'my unresolved Jira tickets', 'whats left to do', 'which tasks are still pending for me',
        'which of my tickets are not finished', 'outstanding work for me',
        'tasks left for me', 'how much work do i have left', 'my tasks left to complete',
        'my remaining issues', 'what are my tasks', 'what tasks do i have',
        'what am i supposed to finish', 'my backlog', 'what is left on my todo list',
        'my open assigned tasks', 'which tasks are still assigned to me',
    ],
    'default': [
        'my jira tasks','jira tasks assigned to me','recent jira tasks','jira tasks','open pull requests',
        'which prs do i have left to review','my open pull requests','which prs do i have',
        'what events do i have left today','what meetings have i got left','what meetings are left',
        'what work did we do','my recently created calendar events','what has the team been doing',
        'create a task', 'delete an issue','read comments on ABC-2','create a task for my remaining work',
        'what tasks has emma got left', 'what are the tasks for alex','all issues','unassigned tickets',
        'open tasks for our team','tasks still open for the team','which tasks do we have left',
        'schedule a meeting to talk about my work','show me the second task','what is its status',
        'which ones are done','issues with test in the title','add a comment on task TEST-23',
        'a meeting brief','what is pending for mary','latest tasks for our project','who made this pr',
        'summary of my upcoming work meetings','github issues','the comments i made on it',
        'what have sam and jo made recently','my calendar today','my latest deadline',
        'how does this work','how are you','hello','a draft for my task','what is next week',
        'list recent bugs','pull requests authored by me','show open jira tasks in the project',
        'show recent changes by him','what are our outstanding tasks','what tasks are in progress',
        'what have i got on today','my tasks due tomorrow','do i have any meetings left'
    ],
}
X, y = [], []
for label, texts in examples.items():
    for text in texts:
        for prefix in ('', 'please show me ', 'can you list ', 'give me ', 'summarise '):
            X.append(dict.fromkeys(features(prefix+text), 1.))
            y.append(label)
v = DictVectorizer()
clf = LinearSVC(C=3, random_state=51).fit(normalize(v.fit_transform(X)),y)
params = dict(labels=clf.classes_.tolist(), bias=clf.intercept_.round(7).tolist(),
              weights=dict(zip(v.get_feature_names_out(),clf.coef_.T.round(7).tolist())))
Path(__file__).with_name('app').joinpath('services/work.json').write_text(json.dumps(params,sort_keys=True)+'\n')
