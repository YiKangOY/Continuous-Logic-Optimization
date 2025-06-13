# Copyright (C) 2022. Huawei Technologies Co., Ltd. All rights reserved. Redistribution and use in source and binary 
# forms, with or without modification, are permitted provided that the following conditions are met: 
#
# 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
# disclaimer. 
#
# 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the 
# following disclaimer in the documentation and/or other materials provided with the distribution. 
#
# 3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote 
# products derived from this software without specific prior written permission. 
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, 
# INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE 
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, 
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR 
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, 
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE 
# USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE. 

from subprocess import check_output
from typing import List, Dict


class Action:
    """ abc action """

    def __init__(self, act_id: str, act_str: str):
        """

        Args:
            act_id: action id
            act_str: string used to apply the action
        """
        self.act_id = act_id
        self.act_str = act_str

    def __repr__(self):
        return f"{self.act_id} -> {self.act_str}"


class ActionSimple(Action):
    """ Action for which act_str = act_id + ;  """

    def __init__(self, act_id: str):
        """

        Args:
            act_id: action id
        """
        super().__init__(act_id=act_id, act_str=act_id + ';')


class ActionCompo(Action):

    def __init__(self, act_id: str):
        """

        Args:
            act_id: action id
        """
        act_str = f'&get -n; {act_id}; &put;'
        super().__init__(act_id=act_id, act_str=act_str)

BALANCE = ActionSimple('b')
RESUB_Z = ActionSimple('rsz')
REWRITE_Z = ActionSimple('rwz')
REFACTOR = ActionSimple('rf')
RESUB = ActionSimple('rs')
REWRITE = ActionSimple('rw')
REFACTOR_Z = ActionSimple('rfz')

FRAIG = ActionSimple('fraig')
SOPB = ActionCompo('&sopb')
BLUT = ActionCompo('&blut')
DSDB = ActionCompo('&dsdb')
STRASH = ActionSimple('strash')

STD_ACTION_SPACE: List[Action] = [
    BALANCE,
    RESUB_Z,
    REWRITE_Z,
    REFACTOR,
    RESUB,
    REWRITE,
    REFACTOR_Z,
]

EXTENDED_ACTION_SPACE: List[Action] = [
    REWRITE,
    REWRITE_Z,
    REFACTOR,
    REFACTOR_Z,
    RESUB,
    RESUB_Z,
    BALANCE,
    FRAIG,
    SOPB,
    BLUT,
    DSDB
]

STRASH_EXTENDED_ACTION_SPACE: List[Action] = [
    REWRITE,
    REWRITE_Z,
    REFACTOR,
    REFACTOR_Z,
    RESUB,
    RESUB_Z,
    BALANCE,
    FRAIG,
    SOPB,
    BLUT,
    DSDB,
    STRASH
]

ACTION_SPACES: Dict[str, List[Action]] = {
    'standard': STD_ACTION_SPACE,
    'extended': EXTENDED_ACTION_SPACE,
    'strash_extended': STRASH_EXTENDED_ACTION_SPACE

}

if __name__ == '__main__':
    action_space=ACTION_SPACES['extended']
    print(action_space[10].act_str)
    print(len(action_space))
