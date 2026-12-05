import os
import unittest
from unittest.mock import patch

import submission


class StagingConfigTests(unittest.TestCase):
    def test_environment_values_override_streamlit_secrets(self):
        secrets = {
            'STAGING_GITHUB_TOKEN': 'old-token',
            'STAGING_GITHUB_REPO': 'old-owner/old-repo',
        }
        with patch.dict(os.environ, {
            'STAGING_GITHUB_TOKEN': 'new-token',
            'STAGING_GITHUB_REPO': 'new-owner/new-repo',
        }, clear=True):
            self.assertEqual(
                submission.staging_config(secrets),
                ('new-token', 'new-owner/new-repo'),
            )

    def test_environment_values_work_without_streamlit_secrets(self):
        with patch.dict(os.environ, {
            'STAGING_GITHUB_TOKEN': 'env-token',
            'STAGING_GITHUB_REPO': 'owner/repo',
        }, clear=True):
            self.assertEqual(
                submission.staging_config(),
                ('env-token', 'owner/repo'),
            )

    def test_streamlit_secrets_remain_supported(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                submission.staging_config({
                    'STAGING_GITHUB_TOKEN': 'secret-token',
                    'STAGING_GITHUB_REPO': 'owner/repo',
                }),
                ('secret-token', 'owner/repo'),
            )


if __name__ == '__main__':
    unittest.main()
