import unittest
from app.services.work import personal_plan


class Work(unittest.TestCase):
    def test_activity(self):
        for text in ("What work have I made recently", "What did I do lately?", "Show my recent contributions"):
            plan = personal_plan("jira_action", text)
            self.assertEqual(plan["operation"], "recent_work")
            self.assertEqual(plan["sources"], ["jira", "github"])

    def test_pending(self):
        for text in ("Which tasks do I have left?", "What is outstanding for me?", "What is left on my todo list?"):
            self.assertEqual(personal_plan("jira_context", text)["operation"], "remaining_work")

    def test_no_broadening(self):
        for text in ("List my Jira tasks", "What does Maria have left?", "What does my team have left?",
                     "Create a task for my remaining work", "My tasks due tomorrow", "My events left today",
                     "Delete my pending tasks", "What work have I made for Pat?", "Comment on KAN-2: my work",
                     "What tasks do I have left for this sprint?", "Which PRs need my review?"):
            self.assertIsNone(personal_plan("jira_context", text), text)
